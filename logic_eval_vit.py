import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import ViTModel
from datasets import load_dataset
from torchvision import transforms
from tqdm import tqdm
from PIL import Image
import numpy as np
import random
import torch.backends.cudnn as cudnn
from sklearn.metrics import confusion_matrix
import os
import json
import re
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from torchvision.transforms import InterpolationMode
from torchvision.ops import generalized_box_iou
from safetensors.torch import load_file

from LoraPrune.multi_task_lora import MultiTaskLoraConfig, LoraModel, MultiTaskLinearS1TE
from LoraPrune.peft_model import get_peft_model

# ---------------------------------------------------
# Set Random Seed
# ---------------------------------------------------
np.random.seed(42)
random.seed(42)
cudnn.deterministic = True
cudnn.benchmark = False
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
    torch.cuda.manual_seed_all(42)

def worker_init_fn(worker_id):
    np.random.seed(42 + worker_id)
    random.seed(42 + worker_id)

# -------------------------------------------------
# 1. Model Architecture
# -------------------------------------------------
class ASPP(nn.Module):
    def __init__(self, in_channels=768, out_channels=256, rates=[6, 12, 18]):
        super(ASPP, self).__init__()
        self.convs = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0),
            *[nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=r, dilation=r)
              for r in rates]
        ])
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv1x1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
        self.final_conv = nn.Conv2d(1280, out_channels, kernel_size=1)
    
    def forward(self, x):
        aspp_outs = [conv(x) for conv in self.convs]  # 每個 ASPP 分支處理

        global_feat = self.global_avg_pool(x)  # 全局平均池化
        global_feat = self.conv1x1(global_feat)
        global_feat = F.interpolate(global_feat, size=x.shape[2:], mode='bilinear', align_corners=False)
        
        aspp_outs.append(global_feat)

        features = torch.cat(aspp_outs, dim=1)  # **Concatenate 所有輸出**

        return self.final_conv(features)  # (B, 256, H, W)

class MultiTaskViTWithLoRAS1TE(nn.Module):
    def __init__(self, vit_name='google/vit-large-patch16-224', aspp_out_channels=256): #facebook/deit-base-patch16-224
        super(MultiTaskViTWithLoRAS1TE, self).__init__()
        
        # Load ViT model
        self.vit = ViTModel.from_pretrained(vit_name)
        vit_out_channels = self.vit.config.hidden_size

        print_model_parameters_info(self.vit)
        
        # LoRA Configuration
        self.peft_config = MultiTaskLoraConfig(
            r=8,
            lora_alpha=32,
            target_modules=["query", "key", "value", "output.dense", "intermediate.dense"],
            lora_dropout=0.01,
            task_type="IMAGE_CLASSIFICATION",
            peft_type="LORA",
            tasks=["segmentation", "depth", "normal", "classification", "detection"],
            trainable_scale_shared=False,
            trainable_scale_per_task=False,
            use_task_mask=True,
            use_shared_mask=True,
        )
        
        # Apply LoRA to ViT model
        self.vit = get_peft_model(self.vit, self.peft_config)

        # ✅ 覆蓋 ViTModel 的 forward 方法，確保它只接受 pixel_values
        def vit_forward_override(self, pixel_values, **kwargs):
            return self.base_model.model(pixel_values=pixel_values, **kwargs)

        # ✅ 將自定義 forward 覆蓋到 ViT 模型
        self.vit.forward = vit_forward_override.__get__(self.vit, self.vit.__class__)

        # for name, module in self.vit.named_modules():
        #     print(f"Module Name: {name}, Module Type: {type(module)}")
        
        # ASPP Module for feature extraction
        self.aspp = ASPP(vit_out_channels, aspp_out_channels)
        
        # Task-specific heads
        self.segmentation_head = nn.Conv2d(aspp_out_channels, 40, kernel_size=1)
        self.depth_head = nn.Conv2d(aspp_out_channels, 1, kernel_size=1)
        self.normal_head = nn.Conv2d(aspp_out_channels, 3, kernel_size=1)
        self.classification_head = nn.Linear(vit_out_channels, 102)

        self.num_queries = 100  # 一般 DETR-style 預設 100 個物件
        self.detection_queries = nn.Parameter(torch.randn(self.num_queries, vit_out_channels))  # Learnable queries
        self.detection_bbox_head = nn.Linear(vit_out_channels, 4)
        self.detection_class_head = nn.Linear(vit_out_channels, 6)  # 5 類別

        self.task_num = 5
        self.task_embedding_dim = 1024
        self.num_layers = count_layers_by_pattern(self.vit)
        # self.task_map = {"segmentation" : 0, "classification": 1, "detection": 2}
        # self.task_list = {0 : "segmentation", 1 : "classification", 2 : "detection"}
        self.task_map = {"segmentation" : 0, "depth" : 1, "normal" : 2, "classification": 3, "detection": 4}
        self.task_list = {0 : "segmentation", 1 : "depth", 2 : "normal", 3 : "classification", 4 : "detection"}

        self.task_embedding_table = nn.Embedding(self.task_num, self.task_embedding_dim)

        # gate network per layer (1 linear layer)
        self.gate_networks = nn.ModuleDict({
            f"layer_{i}": nn.Sequential(
                nn.Linear(self.task_embedding_dim, 2),
                nn.Sigmoid()  # 給範圍在 0~1 的 gating weight
            ) for i in range(self.num_layers)
        })

        # self.gate_network = nn.Sequential(
        #     nn.Linear(self.task_embedding_dim, 2),
        #     nn.Sigmoid()  # 給範圍在 0~1 的 gating weight
        # )

    def forward(self, x, task_name):

        if isinstance(task_name, torch.Tensor):
            task_name = self.task_list[int(task_name.item())]
    
        device = next(self.parameters()).device

        task_embedding = self.task_embedding_table(torch.tensor(self.task_map[task_name], dtype=torch.long, device=device))

        for name, module in self.vit.named_modules():
            if isinstance(module, MultiTaskLinearS1TE):
                layer_idx = find_layer(name)
                module.set_current_task(task_name, task_embedding)
                module.set_gate_fn(self.gate_networks[f'layer_{layer_idx}'])
                # module.set_gate_fn(self.gate_network)
        
        features = self.vit(pixel_values=x).last_hidden_state  # (B, 197, 768)
        features = features[:, 1:, :]  # Remove CLS token
        b, n, c = features.shape
        h = w = int(n ** 0.5)
        
        features = features.transpose(1, 2).reshape(b, c, h, w)  # Convert to (B, C, H, W)
        features = self.aspp(features)  # Process with ASPP

        # **根據 `task_name` 選擇對應的 head**
        if task_name == "segmentation":
            return self.segmentation_head(features)
        elif task_name == "depth":
            return self.depth_head(features)
        elif task_name == "normal":
            return self.normal_head(features)
        elif task_name == "classification":
            cls_token = self.vit(pixel_values=x).last_hidden_state[:, 0]  # [B, C]
            return self.classification_head(cls_token)
        elif task_name == "detection":
            B = x.shape[0]
            query_embed = self.detection_queries.unsqueeze(0).expand(B, -1, -1)  # [B, num_queries, C]
            vit_output = self.vit(pixel_values=x).last_hidden_state  # [B, 197, C]
            
            # 假設你有 attention decoder 可以加上去，或暫時簡單用 query + mean feature
            pooled_feat = vit_output[:, 1:, :].mean(dim=1).unsqueeze(1).expand(B, self.num_queries, -1)
            detection_feat = pooled_feat + query_embed  # [B, num_queries, C]
            
            bboxes = self.detection_bbox_head(detection_feat)         # [B, 100, 4]
            bboxes = bboxes.sigmoid()  # 限制在 [0, 1]
            class_logits = self.detection_class_head(detection_feat)  # [B, 100, num_classes]
            
            return {"pred_boxes": bboxes, "pred_logits": class_logits}
        else:
            raise ValueError(f"Unknown task_name: {task_name}")

# -------------------------------------------------
# 2. Other Related Functions
# -------------------------------------------------
def print_sample_dim_info(dataset, on = True):
    
    if not on:
        return
    
    # 取得一個 sample
    sample = next(iter(dataset))

    # 印出 sample 的所有鍵值
    for key, value in sample.items():
        if isinstance(value, torch.Tensor):
            print(f"{key}: shape={value.shape}, dtype={value.dtype}")
        else:
            print(f"{key}: {type(value)}")

def print_model_parameters_info(m):
    total_params = sum(p.numel() for p in m.parameters())
    trainable_params = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(f"# of total parameters: {total_params}")
    print(f"# of trainable parameters: {trainable_params}")

def compute_metrics(seg_pred, seg_gt, depth_pred, depth_gt, normal_pred, normal_gt):
    metrics = {}

    # **Segmentation Metrics**
    with torch.no_grad():
        seg_pred = F.interpolate(seg_pred, size=(224, 224), mode="bilinear", align_corners=False)
        seg_pred = torch.argmax(seg_pred, dim=1)
        seg_gt = seg_gt.squeeze(1)

        save_segmentation_tensor(seg_pred[0], prefix="seg_pred", save_dir="pred_images")
        save_segmentation_tensor(seg_gt[0], prefix="seg_gt", save_dir="pred_images")

        valid_mask = (seg_gt >= 0) & (seg_gt < 40)  # 過濾無效標籤 (-1)

        intersection = torch.logical_and(seg_pred == seg_gt, valid_mask).sum(dim=(1, 2))
        union = torch.logical_or(seg_pred == seg_gt, valid_mask).sum(dim=(1, 2))
        iou = (intersection / (union + 1e-6)).mean().item()
        metrics["mIoU"] = iou

        correct = ((seg_pred == seg_gt) & valid_mask).sum()
        total = valid_mask.sum()
        metrics["Pixel Accuracy"] = (correct / (total + 1e-6)).item()

    new_mat = confusion_matrix(seg_gt.cpu().view(-1), seg_pred.cpu().view(-1), labels=np.arange(40))
    metrics["Confusion Matrix"] = new_mat

    # **Depth Metrics**
    with torch.no_grad():
        depth_pred = F.interpolate(depth_pred, size=(224, 224), mode="bilinear", align_corners=False)
        mask = (depth_gt > 0) & (depth_gt != 255)

        depth_output_true = depth_pred[mask]
        depth_gt_true = depth_gt[mask]

        abs_err = torch.abs(depth_output_true - depth_gt_true).mean().item()
        rel_err = (torch.abs(depth_output_true - depth_gt_true) / (depth_gt_true + 1e-6)).mean().item()

        ratio = torch.maximum(
            torch.clamp(depth_output_true / (depth_gt_true + 1e-6), min=1e-6),
            torch.clamp(depth_gt_true / (depth_output_true + 1e-6), min=1e-6)
        )

        sigma_1_25 = (ratio < 1.25).float().mean().item() * 100
        sigma_1_25_2 = (ratio < 1.25 ** 2).float().mean().item() * 100
        sigma_1_25_3 = (ratio < 1.25 ** 3).float().mean().item() * 100

        metrics["Depth Abs Error"] = abs_err
        metrics["Depth Rel Error"] = rel_err
        metrics["Depth σ_1.25"] = sigma_1_25
        metrics["Depth σ_1.25^2"] = sigma_1_25_2
        metrics["Depth σ_1.25^3"] = sigma_1_25_3

    # **Surface Normal Metrics**
    with torch.no_grad():
        normal_pred = F.interpolate(normal_pred, size=(224, 224), mode="bilinear", align_corners=False)
        normal_pred = F.normalize(normal_pred, p=2, dim=1)
        normal_gt = F.normalize(normal_gt, p=2, dim=1)  # **❌ 這裡可能會有 NaN 問題**

        dot_product = (normal_pred * normal_gt).sum(dim=1).clamp(-1, 1)  # 限制範圍 (-1, 1)
        angles = torch.acos(dot_product) * (180.0 / torch.pi)  # 轉換為角度

        metrics["Normal Angle Mean"] = angles.mean().item()
        metrics["Normal Angle Median"] = angles.median().item()
        metrics["Normal Angle 11.25"] = (angles < 11.25).float().mean().item() * 100
        metrics["Normal Angle 22.5"] = (angles < 22.5).float().mean().item() * 100
        metrics["Normal Angle 30"] = (angles < 30).float().mean().item() * 100

    return metrics

def print_bar(num):
    print("=" * num)

def save_segmentation_image(dataset, idx=0, prefix="original", save_dir="show_images"):
    """
    儲存 dataset 中指定索引的 segmentation 圖像，不改變原始大小，也不顯示。

    參數:
    - dataset: `datasets.Dataset`，需包含 'segmentation' 欄位
    - idx: `int`，要儲存的圖片索引
    - prefix: `str`，存檔名稱前綴
    - save_dir: `str`，儲存的資料夾名稱
    """

    # 確保資料夾存在
    os.makedirs(save_dir, exist_ok=True)

    # 取得 segmentation 數據
    sample = dataset[idx]
    segmentation = sample['segmentation'].numpy()  # 轉為 numpy 格式

    # 儲存影像
    save_path = os.path.join(save_dir, f"{prefix}_segmentation_{idx}.png")
    plt.imsave(save_path, segmentation, cmap='viridis')  # 直接儲存，不顯示

    print(f"已儲存 segmentation 圖片至 {save_path}")

def save_segmentation_tensor(tensor, prefix="seg_pred", save_dir="show_images"):
    """
    儲存 segmentation tensor 到圖片，確保相同類別對應相同顏色（支援 40 類別）。

    參數:
    - tensor: `torch.Tensor` or `numpy.ndarray`，segmentation 資料
    - prefix: `str`，存檔名稱前綴
    - save_dir: `str`，儲存的資料夾名稱
    """

    os.makedirs(save_dir, exist_ok=True)

    # 確保 tensor 是 numpy 格式
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.cpu().numpy()

    # 確保 segmentation 為 2D 格式
    if tensor.ndim == 3 and tensor.shape[0] == 1:
        tensor = tensor.squeeze(0)

    # 定義 40 類別對應的顏色
    class_colors = {
        0: (0, 0, 0),       # 黑色
        1: (1, 0, 0),       # 紅色
        2: (0, 0, 1),       # 藍色
        3: (0, 1, 0),       # 綠色
        4: (1, 1, 0),       # 黃色
        5: (1, 0, 1),       # 紫色
        6: (0, 1, 1),       # 青色
        7: (0.5, 0.5, 0.5), # 灰色
        8: (0.5, 0, 0),     # 深紅
        9: (0, 0.5, 0),     # 深綠
        10: (0, 0, 0.5),    # 深藍
        11: (1, 0.5, 0),    # 橘色
        12: (0.5, 1, 0),    # 黃綠色
        13: (0, 1, 0.5),    # 綠藍色
        14: (0.5, 0, 1),    # 紫藍色
        15: (1, 0, 0.5),    # 桃紅
        16: (0.75, 0.75, 0.75), # 淺灰
        17: (0.75, 0.5, 0),  # 深橘
        18: (0.5, 0.75, 0),  # 深黃綠
        19: (0, 0.75, 0.5),  # 深綠藍
        20: (0.75, 0, 0.5),  # 深紫
        21: (1, 0.75, 0.75), # 淡紅
        22: (0.75, 1, 0.75), # 淡綠
        23: (0.75, 0.75, 1), # 淡藍
        24: (1, 1, 0.5),     # 黃色
        25: (0.5, 1, 1),     # 淺青
        26: (1, 0.5, 1),     # 淺紫
        27: (0.25, 0.25, 0.25), # 更深灰
        28: (0.75, 0.25, 0),  # 暗橘
        29: (0.25, 0.75, 0),  # 暗黃綠
        30: (0, 0.25, 0.75),  # 暗藍
        31: (0.25, 0, 0.75),  # 暗紫
        32: (0.25, 0.75, 0.75), # 暗青
        33: (0.75, 0.25, 0.75), # 暗粉
        34: (0.25, 0.75, 0.25), # 暗綠
        35: (0.75, 0.75, 0.25), # 淺棕
        36: (0.5, 0.5, 0.25),   # 深棕
        37: (0.5, 0.25, 0.5),   # 暗玫紅
        38: (0.25, 0.5, 0.5),   # 暗藍綠
        39: (0.5, 0.25, 0.25)   # 暗紅棕
    }

    # 轉換類別數據為 RGB 顏色影像
    height, width = tensor.shape
    color_image = np.zeros((height, width, 3), dtype=np.uint8)  # 建立 RGB 影像

    for class_idx, color in class_colors.items():
        mask = (tensor == class_idx)  # 找到對應 class 的像素位置
        color_image[mask] = np.array(color) * 255  # 轉換為 0~255 RGB

    # 儲存影像
    save_path = os.path.join(save_dir, f"{prefix}.png")
    plt.imsave(save_path, color_image)

def save_depth_image(dataset, idx=0, prefix="original", save_dir="show_images"):
    """
    儲存 dataset 中指定索引的 depth 圖像，不顯示。

    參數:
    - dataset: `datasets.Dataset`，需包含 'depth' 欄位
    - idx: `int`，要儲存的圖片索引
    - prefix: `str`，存檔名稱前綴
    - save_dir: `str`，儲存的資料夾名稱
    """

    # 確保資料夾存在
    os.makedirs(save_dir, exist_ok=True)

    # 取得數據
    sample = dataset[idx]
    depth = sample['depth'].numpy()  # 轉為 numpy 格式

    # **將 depth 標準化到 0~1 之間，避免顏色範圍錯誤**
    depth_min, depth_max = depth.min(), depth.max()
    depth_normalized = (depth - depth_min) / (depth_max - depth_min + 1e-6)  # 避免除以零

    # 儲存影像
    save_path = os.path.join(save_dir, f"{prefix}_depth_{idx}.png")
    plt.imsave(save_path, depth_normalized.squeeze(0), cmap='inferno')  # `inferno` 適合視覺化深度
    print(f"已儲存 depth 圖片至 {save_path}")

def enable_fine_tuning(model: nn.Module):
    """
    只 fine-tune LoRA、ViT pooler 層（dense.bias, dense.weight）、以及最後的 heads。
    """
    # **鎖定整個模型參數**
    for param in model.parameters():
        param.requires_grad = False

    # **解鎖 LoRA 相關參數**
    for module in model.modules():
        if isinstance(module, MultiTaskLinearCustom):
            # ✅ 共享 LoRA 分支
            if module.lora_A is not None:
                module.lora_A.weight.requires_grad = True
            if module.lora_B is not None:
                module.lora_B.weight.requires_grad = True

            # ✅ 各個 Task-specific LoRA
            if module.lora_tasks_A is not None:
                for task_name in module.lora_tasks_A:
                    module.lora_tasks_A[task_name].weight.requires_grad = True
                    module.lora_tasks_B[task_name].weight.requires_grad = True

    # **解鎖 ViT Pooler**
    if hasattr(model.vit, "pooler"):
        if hasattr(model.vit.pooler, "dense"):
            model.vit.pooler.dense.weight.requires_grad = True
            model.vit.pooler.dense.bias.requires_grad = True

    for param in model.aspp.parameters():
        param.requires_grad = True

    # **解鎖 Task-Specific Heads**
    model.segmentation_head.weight.requires_grad = True
    model.segmentation_head.bias.requires_grad = True

    model.depth_head.weight.requires_grad = True
    model.depth_head.bias.requires_grad = True

    model.normal_head.weight.requires_grad = True
    model.normal_head.bias.requires_grad = True

    print("✅ Fine-tuning Enabled: LoRA, ViT Pooler, and Task Heads")

def save_lora_model(lora_model: LoraModel, save_directory: str):
    """
    將 LoraModel 的 config + state_dict 存到指定目錄。
    - adapter_config.json 存的是 LoraConfig
    - adapter_model.bin 存的是 LoRA 層的所有參數 (包含 lora_mask)
    """
    os.makedirs(save_directory, exist_ok=True)

    # 1. 儲存 LoRA 的設定 (LoraConfig)
    #    你可以用 to_dict() 或 asdict()，視你的實作而定
    lora_config_dict = lora_model.peft_config.to_dict()  # 或者 lora_model.peft_config.to_dict()
    if isinstance(lora_config_dict.get("target_modules"), set):
        lora_config_dict["target_modules"] = list(lora_config_dict["target_modules"])
    config_path = os.path.join(save_directory, "adapter_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(lora_config_dict, f, indent=2, ensure_ascii=False)

    # 2. 儲存 LoRA 的參數 (包含 lora_A, lora_B, lora_mask, 以及任何自訂 buffer/param)
    #    這裡直接存 entire lora_model.state_dict()
    adapter_path = os.path.join(save_directory, "adapter_model.bin")
    torch.save(lora_model.state_dict(), adapter_path)
    print(f"[LoRA] adapter_config.json + adapter_model.bin 已儲存在 {save_directory}")

def load_lora_model(base_model: nn.Module, adapter_dir: str):

    adapter_path = os.path.join(adapter_dir, "adapter_model.bin")
    state_dict = torch.load(adapter_path, map_location="cpu")
    base_model.load_state_dict(state_dict, strict=False)
    print(f"[LoRA] 已載入 {adapter_dir} 中的 adapter_config + adapter_model.bin")
    return base_model

def load_full_model(base_model: nn.Module, model_dir: str):
    """
    載入一般模型（非LoRA）的完整參數。
    - base_model: 要載入參數的模型實例，需事先定義好架構
    - model_dir: 儲存模型的資料夾，應該包含 model.bin
    """
    model_path = os.path.join(model_dir, "model.bin")
    state_dict = torch.load(model_path, map_location="cpu")
    base_model.load_state_dict(state_dict)
    print(f"[MODEL] 已載入 {model_path}")
    return base_model

def check_lora_mask(model: nn.Module):

    for name, module in model.named_modules():
        if isinstance(module, MultiTaskLinearCustom) and hasattr(module, "lora_mask"):
            # 這裡用 torch.all(...) 檢查是否所有元素皆為 True
            is_all_ones = torch.all(module.lora_mask == 1).item()
            print(f"Module: {name} | lora_mask 全部為 1: {bool(is_all_ones)}")

def count_layers_by_pattern(model, pattern="encoder.layer"):
    layer_indices = set()

    for name, module in model.named_modules():
        match = re.search(rf"{pattern}\.(\d+)", name)  # 找出層的索引
        if match:
            layer_indices.add(int(match.group(1)))

    num_layers = max(layer_indices) + 1 if layer_indices else 0
    print(f"模型共有 {num_layers} 層（根據 `{pattern}` 統計）")
    return num_layers

def find_layer(name, pattern="encoder.layer"):
    match = re.search(rf"{pattern}\.(\d+)", name)  # 找出層的索引
    layer_idx = -1
    if match:
        layer_idx = int(match.group(1))
    return layer_idx

def plot_lora_distribution(model, save_dir="lora_distribution"):
    """
    繪製每一層的 LoRA 分佈，儲存為圖片。

    - x 軸: LoRA index (0, 1, 2)
    - y 軸: 權重大小
    - 每一個圖代表一層的 LoRA 權重
    - 三個不同顏色的曲線代表 segmentation, depth, normal 三個任務
    """
    os.makedirs(save_dir, exist_ok=True)

    task_list = ["segmentation", "depth", "normal"]
    num_layers = model.num_layers  # 假設 model.num_layers 已經定義
    device = next(model.parameters()).device  # 取得模型裝置

    for layer_idx in range(num_layers):
        plt.figure(figsize=(6, 4))
        
        for task in task_list:
            task_id = model.task_map[task]  # 取得該任務的索引
            task_embedding = model.task_embedding_table(torch.tensor(task_id, dtype=torch.long, device=device))
            weights = model.gate_networks[f"layer_{layer_idx}"](task_embedding).cpu().detach().numpy()  # 取出 gate network 結果

            plt.plot(range(len(weights)), weights, marker='o', label=f"{task}")  # 繪製折線圖

        plt.xlabel("LoRA Index")
        plt.ylabel("Weight Magnitude")
        plt.title(f"Layer {layer_idx} - LoRA Weight Distribution")
        plt.legend()
        plt.grid()

        # 儲存圖片
        save_path = os.path.join(save_dir, f"layer_{layer_idx}_lora_distribution.png")
        plt.savefig(save_path)
        plt.close()

    print(f"所有 LoRA 分佈圖已儲存至 `{save_dir}` 內。")

def prune_model_linear_layers_unstructured(model: nn.Module, amount: float = 0.6):
    """
    對模型中所有 nn.Linear 層進行 unstructured 剪枝。
    `amount=0.5` 表示剪掉 50% 權重。
    """
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and "vit.encoder.layer" in name:
            prune.l1_unstructured(module, name='weight', amount=amount)
            print(f"[PRUNE] 剪枝 {name}.weight {amount * 100}%")

    return model

def prune_model_linear_layers_structured(model: nn.Module, amount: float = 0.6):
    """
    對模型中所有 nn.Linear 層進行 structured 剪枝。
    `amount=0.5` 表示剪掉 50% 權重。
    """
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and "vit.encoder.layer" in name:
            if "output" in name:
                prune.ln_structured(module, name='weight', amount=amount, n=1, dim=1)
            else:
                prune.ln_structured(module, name='weight', amount=amount, n=1, dim=0)
            print(f"[PRUNE] 剪枝 {name}.weight {amount * 100}%")

    return model

def calculate_remaining_weight_ratio(model: nn.Module):
    """
    計算模型中所有被剪枝過的權重中，還保留（未被 mask 掉）的比例。
    僅對有 `weight_mask` 的 module 做統計。
    """
    total_weight = 0
    remaining_weight = 0

    for name, module in model.named_modules():
        if hasattr(module, 'weight_mask'):
            mask = module.weight_mask
            total_weight += mask.numel()
            remaining_weight += mask.sum().item()
            print(f"[INFO] {name}: {remaining_weight}/{total_weight} 剩下比例 = {remaining_weight / total_weight:.4f}")

    if total_weight == 0:
        print("[WARN] 沒有找到被剪枝的層（含 weight_mask）")
        return 1.0  # 預設全保留

    ratio = remaining_weight / total_weight
    print(f"[TOTAL] 模型剩餘權重比例: {ratio:.4f}")
    return ratio

def stratified_sample(dataset, target_size):
    label_to_indices = {}
    for i, sample in enumerate(dataset):
        label = sample['label']
        label_to_indices.setdefault(label, []).append(i)

    selected_indices = []
    labels = sorted(label_to_indices.keys())
    total_labels = len(labels)
    per_class_quota = target_size // total_labels

    for label in labels:
        indices = label_to_indices[label]
        random.shuffle(indices)
        selected_indices.extend(indices[:per_class_quota])

    while len(selected_indices) < target_size:
        label = random.choice(labels)
        candidates = label_to_indices[label]
        for idx in candidates:
            if idx not in selected_indices:
                selected_indices.append(idx)
                break

    return dataset.select(selected_indices)

def preprocess_nyu(sample):
    img_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Segmentation 使用最近鄰插值，確保標籤不被改變
    segmentation_transform = transforms.Resize((224, 224), interpolation=InterpolationMode.NEAREST)

    # Image 處理
    sample['image'] = img_transform(sample['image'])
    
    # Segmentation 處理
    sample['segmentation'] = segmentation_transform(sample['segmentation'].unsqueeze(0)).squeeze(0).long() 
    
    # Depth 處理 (使用雙線性插值)
    sample['depth'] = F.interpolate(sample['depth'].unsqueeze(0), size=(224, 224), mode='bilinear', align_corners=False).squeeze(0).float()

    # Normal 處理 (雙線性插值 + 正規化)
    sample['normal'] = F.interpolate(sample['normal'].unsqueeze(0), size=(224, 224), mode='bilinear', align_corners=False).squeeze(0)
    sample['normal'] = F.normalize(sample['normal'], p=2, dim=0)  # 保持單位長度

    return sample

def preprocess_flowers(sample):
    img_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # 如果圖片是 torch.Tensor，將其轉換為 PIL.Image
    if isinstance(sample['image'], torch.Tensor):
        sample['image'] = transforms.ToPILImage()(sample['image'])

    sample['image'] = img_transform(sample['image'])
    sample['label'] = sample['label']  # 已經是整數格式

    return sample

def coco_box_to_xyxy(box):
        # Convert [x, y, w, h] to [x1, y1, x2, y2]
        x, y, w, h = box
        return [x, y, x + w, y + h]

def preprocess_cppe(sample):
    img_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 如果是 Tensor 先轉 PIL
    if isinstance(sample['image'], torch.Tensor):
        sample['image'] = transforms.ToPILImage()(sample['image'])

    # 若圖片是 RGBA，轉為 RGB
    if sample['image'].mode != 'RGB':
        sample['image'] = sample['image'].convert('RGB')

    orig_w, orig_h = sample['image'].size  # 原始寬高（在 Resize 前）

    sample['image'] = img_transform(sample['image'])  # Resize + ToTensor + Normalize

    # 處理 box
    boxes = [coco_box_to_xyxy(b) for b in sample['objects']['bbox']]
    boxes = [[x1 / orig_w, y1 / orig_h, x2 / orig_w, y2 / orig_h] for (x1, y1, x2, y2) in boxes]  # Normalize
    labels = sample['objects']['category']

    sample['boxes'] = torch.tensor(boxes, dtype=torch.float32)
    sample['labels'] = torch.tensor(labels, dtype=torch.int64)

    return sample

def detection_collate_fn(batch):
    # batch 是一個 list，每個元素是 dictionary
    images = torch.stack([item['image'] for item in batch])
    boxes = [item['boxes'] for item in batch]
    labels = [item['labels'] for item in batch]
    return {
        "image": images,
        "boxes": boxes,
        "labels": labels
    }

def detection_iou_score(pred_boxes, gt_boxes):
    if pred_boxes.numel() == 0 or gt_boxes.numel() == 0:
        return 0.0
    ious = generalized_box_iou(pred_boxes, gt_boxes)  # shape: (N_pred, N_gt)
    ious = ious.clamp(min=0.0, max=1.0)  # 防止超出範圍
    best_ious = ious.max(dim=0).values
    return best_ious.mean().item()
# -------------------------------------------------
# Load NYUv2 + Flowers102 Datasets
# -------------------------------------------------
nyu = load_dataset('tanganke/nyuv2')
flowers = load_dataset('nkirschi/oxford-flowers')
cppe = load_dataset('rishitdagli/cppe-5')

nyu = nyu.with_format('torch')
flowers = flowers.with_format('torch')
cppe = cppe.with_format('torch')

val_nyu = nyu['val']
val_flowers_full = flowers['test']
val_cppe = cppe['test']

# 根據 nyu 數量下采樣 flowers
val_flowers = stratified_sample(val_flowers_full, len(val_nyu))

print(f"NYU: val={len(val_nyu)}")
print(f"FLOWERS (sampled): val={len(val_flowers)}")
print(f"CPPE (sampled): val={len(val_cppe)}")

val_nyu = val_nyu.map(preprocess_nyu)
val_flowers = val_flowers.map(preprocess_flowers)
val_cppe = val_cppe.map(preprocess_cppe)

# -------------------------------------------------
# 4. Hyperparameters Setup
# -------------------------------------------------
batch_size = 4

val_nyu_loader = DataLoader(val_nyu, batch_size=batch_size, shuffle=False, worker_init_fn=worker_init_fn)
val_flowers_loader = DataLoader(val_flowers, batch_size=batch_size, shuffle=False, worker_init_fn=worker_init_fn)
val_cppe_loader = DataLoader(val_cppe, batch_size=batch_size, shuffle=False, worker_init_fn=worker_init_fn, collate_fn=detection_collate_fn)

best_save_path = "./ModelWeightsVIT/multi_lora_vit_large_pruned_for_sdnco_p4_b4_w2c2_r8_s1te_tar_ggcp_final"

model = MultiTaskViTWithLoRAS1TE()

model = load_lora_model(model, best_save_path)
# model = load_full_model(model, best_save_path)

# model = prune_model_linear_layers_unstructured(model, amount=0.6)

# calculate_remaining_weight_ratio(model)

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
model.to(device)

# plot_lora_distribution(model)

# for name, module in model.named_modules():
#     print(f"Module Name: {name}, Module Type: {type(module)}")

# check_lora_mask(model)

print_model_parameters_info(model)

task_list = ["segmentation", "depth", "normal", "classification", "detection"]  # 確保與 LoRA 設定一致

# -----------------
# Validation
# -----------------
model.eval()
torch.cuda.reset_peak_memory_stats(device)  # 重置 GPU peak memory 記錄
start_time = time.time()
total_metrics = {
    "mIoU": 0, "Pixel Accuracy": 0,
    "Depth Abs Error": 0, "Depth Rel Error": 0,
    "Depth σ_1.25": 0, "Depth σ_1.25^2": 0, "Depth σ_1.25^3": 0,
    "Normal Angle Mean": 0, "Normal Angle Median": 0,
    "Normal Angle 11.25": 0, "Normal Angle 22.5": 0, "Normal Angle 30": 0
}
num_val_batches = len(val_nyu_loader)

correct_cls = 0
total_cls = 0
num_cls_batches = 0

total_map = 0.0
num_det_batches = 0

with torch.no_grad():
    # ===== NYUv2 =====
    for batch in tqdm(val_nyu_loader, desc=f'Validating NYUv2'):
        images = batch['image'].to(device)
        seg_targets = batch['segmentation'].to(device)
        depth_targets = batch['depth'].to(device)
        normal_targets = batch['normal'].to(device)

        seg_preds = model(images, "segmentation")
        depth_preds = model(images, "depth")
        normal_preds = model(images, "normal")

        batch_metrics = compute_metrics(
            seg_preds, seg_targets,
            depth_preds, depth_targets,
            normal_preds, normal_targets
        )

        for key in total_metrics:
            total_metrics[key] += batch_metrics[key]

    # ===== Classification =====
    for batch in tqdm(val_flowers_loader, desc=f'Validating Classification'):
        cls_images = batch['image'].to(device)
        cls_labels = batch['label'].to(device)

        cls_preds = model(cls_images, "classification")
        preds = torch.argmax(cls_preds, dim=1)
        correct_cls += (preds == cls_labels).sum().item()
        total_cls += cls_labels.size(0)
        num_cls_batches += 1
    
    # ===== Object Detection =====
    for batch in tqdm(val_cppe_loader, desc=f'Validating Detection'):
        det_images = batch['image'].to(device)
        gt_boxes = batch['boxes']
        gt_labels = batch['labels']

        det_out = model(det_images, "detection")
        pred_boxes = det_out["pred_boxes"]  # [B, 100, 4]
        pred_logits = det_out["pred_logits"]  # [B, 100, num_classes]

        for i in range(len(det_images)):
            if gt_boxes[i].numel() == 0 or pred_boxes[i].numel() == 0:
                continue  # skip empty prediction or target

            try:
                img_h, img_w = 224, 224  # 固定 image size
                scale = torch.tensor([img_w, img_h, img_w, img_h], dtype=torch.float32)

                scaled_pred_boxes = pred_boxes[i].cpu() * scale
                scaled_gt_boxes = gt_boxes[i].cpu() * scale

                iou_score = detection_iou_score(scaled_pred_boxes, scaled_gt_boxes)

                total_map += iou_score
                num_det_batches += 1
            except Exception as e:
                print(f"[WARN] Skipped IoU for sample {i} due to error: {e}")


# ===== NYUv2 metrics =====
avg_metrics = {key: total_metrics[key] / num_val_batches for key in total_metrics}

# ===== Classification Accuracy =====
avg_cls_acc = correct_cls / total_cls if total_cls > 0 else 0.0

# ===== Detection mAP (approx. mean IoU for now) =====
avg_map = total_map / num_det_batches if num_det_batches > 0 else 0.0

# ===== 綜合分數（五任務平均）=====
epoch_avg_acc = (
    avg_metrics["mIoU"] +
    avg_metrics["Depth σ_1.25"] +
    avg_metrics["Normal Angle 30"] +
    avg_cls_acc +
    avg_map
) / 5  # 一共 5 個指標

# ===== Print Results =====
print(f"Validation Results:")
print(f"  Segmentation - mIoU: {avg_metrics['mIoU']:.4f}, Pixel Accuracy: {avg_metrics['Pixel Accuracy']:.4f}")
print(f"  Depth - Abs Error: {avg_metrics['Depth Abs Error']:.4f}, Rel Error: {avg_metrics['Depth Rel Error']:.4f}")
print(f"  Depth - σ_1.25: {avg_metrics['Depth σ_1.25']:.2f}%, σ_1.25^2: {avg_metrics['Depth σ_1.25^2']:.2f}%, σ_1.25^3: {avg_metrics['Depth σ_1.25^3']:.2f}%")
print(f"  Normal - Angle Mean: {avg_metrics['Normal Angle Mean']:.2f}, Median: {avg_metrics['Normal Angle Median']:.2f}")
print(f"  Normal - Angle 11.25°: {avg_metrics['Normal Angle 11.25']:.2f}%, 22.5°: {avg_metrics['Normal Angle 22.5']:.2f}%, 30°: {avg_metrics['Normal Angle 30']:.2f}%")
print(f"  Classification - Top-1 Accuracy: {avg_cls_acc*100:.2f}%")
print(f"  Detection - Approx mAP (mean IoU): {avg_map*100:.2f}%")

end_time = time.time()
total_inference_time = end_time - start_time

num_total_samples = len(val_nyu) + len(val_flowers) + len(val_cppe)
avg_latency = total_inference_time / num_total_samples
fps = 1.0 / avg_latency if avg_latency > 0 else 0

max_memory = torch.cuda.max_memory_allocated(device) / (1024 ** 3)  # 轉成 GB

print("\n===== Inference Performance on Jetson =====")
print(f"  Total inference time: {total_inference_time:.2f} s for {num_total_samples} images")
print(f"  Average latency per image: {avg_latency*1000:.2f} ms")
print(f"  Inference FPS: {fps:.2f}")
print(f"  Peak GPU memory usage: {max_memory:.2f} GB")
