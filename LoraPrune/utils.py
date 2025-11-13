import numpy as np
import torch
import torch.nn as nn
import sys
from .lora import Linear#, Linear8bitLt
from .multi_task_lora import MultiTaskLinearS1TE, MultiTaskLinearMOE
import re
import numpy as np
import random
import torch.backends.cudnn as cudnn
from torch.autograd import grad

# ---------------------------------------------------
# Set Random Seed
# ---------------------------------------------------
def set_random_seed(seed=42):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False
    # torch.use_deterministic_algorithms(True, warn_only=False)

set_random_seed(42)

pruning_groups = {'self_attn': ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
                  'mlp': ['up_proj', 'gate_proj'],
                  'block': ['o_proj', 'down_proj']}

pruning_groups_t5 = {'self_attn': ['q', 'k', 'v', 'o'],
                  'ffn_wi': ['wi_1', 'wi_2'],
                  'ffn_wo': ['o', 'wo']}

pruning_groups_vit = {'self_attn': ['query', 'key', 'value', 'attention.output.dense'],
                  'ffn_wo': ['output.dense']}


# NUM_ATTENTION_HEADS = 32
NUM_ATTENTION_HEADS = 16

def _is_target_larer(module):
    return (isinstance(module, MultiTaskLinearMOE) or isinstance(module, MultiTaskLinearS1TE) or isinstance(module, Linear)) and module.is_prune

def unfreeze(model):
    for name, module in model.named_modules():
        if _is_target_larer(module):
            module.weight.requires_grad = True

def freeze(model):
    layers = len(model.model.model.layers)
    freeze_layer = int(layers * 0.1)
    for name, module in model.named_modules():
        if _is_target_larer(module):
            layer = int(name.split('.')[4])
            if layer < freeze_layer or layer == layers-1:
                module.is_prune = False

def init_sensitivity_dict(model):
    sensitivity_record = {}
    for name, module in model.named_modules():
        if _is_target_larer(module):
            module_name = name.split('.')[-1]
            if module_name in pruning_groups['self_attn']:
                head_dim = module.out_features // NUM_ATTENTION_HEADS
                groups = module.out_features // head_dim
            else:
                groups = module.out_features
            #TODO:
            name = ".".join(name.split('.')[:-1])
            if name in sensitivity_record:
                continue
            sensitivity_record[name] = module.lora_A.weight.data.new_zeros(groups)
            # name examples:
            # base_model.model.decoder.block.22.layer.0.SelfAttention
            # base_model.model.decoder.block.22.layer.1.EncDecAttention
            # base_model.model.decoder.block.23.layer.0.SelfAttention
            # base_model.model.decoder.block.23.layer.1.EncDecAttention
    return sensitivity_record

def update_sensitivity_dict(model, s_dict, pruning_type):
    s_all = init_sensitivity_dict(model)
    for name, module in model.named_modules():
        if _is_target_larer(module):
            is_attn = name.split('.')[-1] in pruning_groups['self_attn']
            fan_in = name.split('.')[-1] in pruning_groups['block']
            s = compute_sensitivity(module, is_attn, pruning_type, fan_in)
            name = ".".join(name.split('.')[:-1])
            print(name)
            s_all[name] += s
    for name, imp in s_all.items():
        if torch.isnan(imp.sum()):
            return s_dict
    for name, imp in s_dict.items():
        s_dict[name] = imp * 0.9 + s_all[name] * 0.1
    return s_dict

def compute_sensitivity(layer, is_attn, prune_metric='lora', transpose=False, norm=True):
    a = layer.lora_A.weight.data
    b = layer.lora_B.weight.data
    if prune_metric == 'lora':
        grad_a = layer.lora_A.weight.grad
        grad_b = layer.lora_B.weight.grad
        grad = (grad_b @ a + b @ grad_a - grad_b @ grad_a)
    elif prune_metric == 'magnitude':
        grad = 1
    elif prune_metric == 'grad':
        grad = layer.weight.grad
    else:
        raise NotImplementedError
    if hasattr(layer, 'state'):
        weight = (layer.weight.data * layer.state.SCB.reshape(-1, 1)) / 127
    else:
        weight = layer.weight.data
    s = (grad * (b @ a * layer.scaling + weight)).abs()
    if transpose:
        s = s.t()
    if is_attn:
        # Compute dim?
        head_dim = layer.out_features // NUM_ATTENTION_HEADS
        s = s.reshape(s.shape[0] // head_dim, -1)
    s = s.sum(1)
    if norm:
        s = s / (torch.linalg.norm(s) + 1e-8)
    return s

def prune_fp16_module(module, mask, transpose):
    mask = mask.bool()
    module.train()
    if not transpose:
        module.weight.data = module.weight.data[mask]
        module.out_features = int(mask.sum())
        if module.bias:
            module.bias.data = module.bias.data[mask]
        module.lora_B.weight.data = module.lora_B.weight.data[mask]
        module.lora_B.out_features = int(mask.sum())
    else:
        module.weight.data = module.weight.data[:, mask]
        module.in_features = int(mask.sum())
        module.lora_A.weight.data = module.lora_A.weight.data[:, mask]
        module.lora_A.in_features = int(mask.sum())
    module.merge_weights = True
    module.train(False)

def prune_one_layer(layer):
    ## self_attn
    prune_fp16_module(layer.self_attn.q_proj, layer.self_attn.q_proj.lora_mask, False)
    prune_fp16_module(layer.self_attn.k_proj, layer.self_attn.k_proj.lora_mask, False)
    prune_fp16_module(layer.self_attn.v_proj, layer.self_attn.v_proj.lora_mask, False)
    prune_fp16_module(layer.self_attn.o_proj, layer.self_attn.q_proj.lora_mask, True)
    layer.self_attn.num_heads = int(layer.self_attn.q_proj.lora_mask.sum()) // 128
    layer.self_attn.hidden_size = int(layer.self_attn.q_proj.lora_mask.sum())

    ## mlp
    prune_fp16_module(layer.mlp.gate_proj, layer.mlp.gate_proj.lora_mask, False)
    prune_fp16_module(layer.mlp.up_proj, layer.mlp.up_proj.lora_mask, False)
    prune_fp16_module(layer.mlp.down_proj, layer.mlp.gate_proj.lora_mask, True)

    ## reset mask
    del(layer.self_attn.q_proj.lora_mask)
    del(layer.self_attn.k_proj.lora_mask)
    del(layer.self_attn.v_proj.lora_mask)
    del(layer.mlp.gate_proj.lora_mask)
    del(layer.mlp.up_proj.lora_mask)

def prune(model):
    for layer_id, layer in enumerate(model.model.model.layers):
        print("pruning layer {}".format(layer_id))
        prune_one_layer(layer)

def prune_fp16_module_t5(module, mask, transpose):
    """
    Prune a specific Linear/LoRA module using its mask.
    `mask` 為 Bool Tensor, shape 與 out_features 或 in_features 對應。
    `transpose=False` 表示要剪的是 out_features (對應 weight 的 row)；
    `transpose=True`  表示要剪的是 in_features  (對應 weight 的 column)。
    """
    mask = mask.bool()  # 確保 mask 是布林值
    
    if not transpose:
        # 剪 output dimension (weight 的第一維)
        module.weight.data = module.weight.data[mask]
        module.out_features = int(mask.sum())
        # 如果有 bias 也要一起剪
        if module.bias is not None:
            module.bias.data = module.bias.data[mask]
        # LoRA 的 B 也要沿同樣維度剪
        if hasattr(module, 'lora_B'):
            module.lora_B.weight.data = module.lora_B.weight.data[mask]
            module.lora_B.out_features = int(mask.sum())
    else:
        # 剪 input dimension (weight 的第二維)
        module.weight.data = module.weight.data[:, mask]
        module.in_features = int(mask.sum())
        # LoRA 的 A 也要沿同樣維度剪
        if hasattr(module, 'lora_A'):
            module.lora_A.weight.data = module.lora_A.weight.data[:, mask]
            module.lora_A.in_features = int(mask.sum())
    
    # 下面這些屬性可依你需要自行決定
    module.merge_weights = True
    module.train(False)  # 視需求看要不要在這邊就進 eval 模式

def prune_simulation_fp16_module_t5(module, mask, transpose=False):
    """
    把 mask 為 False 的部份歸零，而不實際刪除任何維度。
    `mask` 為 Bool Tensor, shape 與 module.weight 第一維或第二維對應。
    `transpose=False`  -> 對 output dim (weight 的 row) 做 mask
    `transpose=True`   -> 對 input dim  (weight 的 column) 做 mask
    """
    mask = mask.bool()
    module.train()

    if not transpose:
        # 針對 weight 的第一維 (row) 做 mask
        # True 表示要保留，不做事; False 表示歸 0
        # module.weight.data.shape = [out_features, in_features]
        # mask.shape              = [out_features]
        # unsqueeze 來做 broadcasting
        mask_2d = mask.unsqueeze(1)  # shape [out_features, 1]
        
        # 將對應 False 的位置全部置 0
        module.weight.data = module.weight.data * mask_2d
        
        # 如果有 bias
        if module.bias is not None:
            module.bias.data = module.bias.data * mask

        # 若有 lora_B
        if hasattr(module, 'lora_B'):
            # lora_B.weight.shape = [out_features, r]
            module.lora_B.weight.data = module.lora_B.weight.data * mask_2d
    else:
        # 針對 weight 的第二維 (col) 做 mask
        # module.weight.data.shape = [out_features, in_features]
        # mask.shape              = [in_features]
        mask_2d = mask.unsqueeze(0)  # shape [1, in_features]

        module.weight.data = module.weight.data * mask_2d

        if hasattr(module, 'lora_A'):
            # lora_A.weight.shape = [r, in_features]
            # 需注意不同 LoRA 實作可能 shape 不同
            module.lora_A.weight.data = module.lora_A.weight.data * mask
    module.merge_weights = True
    module.train(False)
    
def prune_relative_attention_bias(attn, old_num_heads, new_num_heads):
    """
    將 attn.relative_attention_bias (nn.Embedding) 從 [num_buckets, old_num_heads] 
    裁減為 [num_buckets, new_num_heads]，保留前 new_num_heads 部分。

    注意：這是「簡易示例」！
         - 假設你確實是保留前 new_num_heads 個 head
         - 若你用更複雜的 pruning (例如不連續 channel)，需要自行調整 indexing。
    """
    if not hasattr(attn, "relative_attention_bias"):
        return  # 可能該層沒有相對位置偏置

    bias_emb = attn.relative_attention_bias  # nn.Embedding
    if not isinstance(bias_emb, nn.Embedding):
        return  # 可能不是預設的 embedding

    # 舊的權重形狀 [num_buckets, old_num_heads]
    old_weight = bias_emb.weight
    num_buckets, emb_heads = old_weight.shape

    # 保險檢查
    if emb_heads != old_num_heads:
        print(f"[Warning] The embedding dimension ({emb_heads}) != old_num_heads ({old_num_heads}). Check your config.")
        return

    if new_num_heads == old_num_heads:
        # 沒有實際縮減 heads，就不動
        return

    if new_num_heads > old_num_heads:
        raise ValueError("new_num_heads cannot be larger than old_num_heads")

    # 建立新的 nn.Embedding
    new_emb = nn.Embedding(num_buckets, new_num_heads)
    new_emb.to(bias_emb.weight.device)

    # 拷貝前 new_num_heads 個維度
    with torch.no_grad():
        new_emb.weight.copy_(old_weight[:, :new_num_heads])

    # 替換回 attn.relative_attention_bias
    attn.relative_attention_bias = new_emb

def prune_one_layer_only_fnn_t5(block, is_decoder=False, old_num_heads=16, head_dim=64):
    """
    block:     T5Block
    is_decoder: 若為 True，表示這是 decoder block，需要處理 cross-attn。
    old_num_heads:  剪枝前 heads 數量 (T5-large = 16)
    head_dim:       每個 head channel 數 (T5-large = 64)

    prune_fp16_module(module, mask, is_output_dim):
      你的剪枝函式，用來依照 lora_mask 拆 row/column。

    注意:
      - 這邊假設 mask 恰好對齊 head boundary，也就是說 channel_pruned % 64 == 0
      - 若你要做真正的 head-wise pruning，需要在生成 lora_mask 時就做「每個 head 對應 64 channels」的 block mask。
    """

    layer_index_ff = 2 if is_decoder else 1 
    
    # ==================================================
    # (1) Feed Forward (DenseReluDense)
    # ==================================================
    ffn = block.layer[layer_index_ff].DenseReluDense
    prune_fp16_module(ffn.wi_0, ffn.wi_0.lora_mask, transpose=False)
    prune_fp16_module(ffn.wi_1, ffn.wi_1.lora_mask, transpose=False)

    # wo 的輸入維度對應 wi_0 的輸出
    prune_fp16_module(ffn.wo, ffn.wi_0.lora_mask, transpose=True)

    # 刪除 mask
    del ffn.wi_0.lora_mask
    del ffn.wi_1.lora_mask
    del ffn.wo.lora_mask

def prune_one_layer_qk_ffn_t5(block, is_decoder=False, old_num_heads=16, head_dim=64):
    """
    block:     T5Block
    is_decoder: 若為 True，表示這是 decoder block，需要處理 cross-attn。
    old_num_heads:  剪枝前 heads 數量 (T5-large = 16)
    head_dim:       每個 head channel 數 (T5-large = 64)

    prune_fp16_module(module, mask, is_output_dim):
      你的剪枝函式，用來依照 lora_mask 拆 row/column。

    注意:
      - 這邊假設 mask 恰好對齊 head boundary，也就是說 channel_pruned % 64 == 0
      - 若你要做真正的 head-wise pruning，需要在生成 lora_mask 時就做「每個 head 對應 64 channels」的 block mask。
    """

    # ==================================================
    # (1) Self-Attention
    # ==================================================
    self_attn = block.layer[0].SelfAttention

    # 1.1) q, k, v
    prune_fp16_module(self_attn.q, self_attn.q.lora_mask, transpose=False)
    prune_fp16_module(self_attn.k, self_attn.k.lora_mask, transpose=False)
    
    # 1.3) 更新 head 數
    inner_dim = int(self_attn.q.lora_mask.sum().item())  # 剩餘 channel 數
    self_attn.n_heads = inner_dim // head_dim

    # 1.5) 刪除 mask
    del self_attn.q.lora_mask
    del self_attn.k.lora_mask

    # ==================================================
    # (2) Decoder 才有的 CrossAttention (EncDecAttention)
    # ==================================================
    layer_index_ff = 1  # 預設 FF 在 block.layer[1] (encoder)
    if is_decoder:
        cross_attn = block.layer[1].EncDecAttention

        # q, k, v
        prune_fp16_module(cross_attn.q, cross_attn.q.lora_mask, transpose=False)
        prune_fp16_module(cross_attn.k, cross_attn.k.lora_mask, transpose=False)

        # 更新 head 數
        inner_dim = int(cross_attn.q.lora_mask.sum().item())
        cross_attn.n_heads = inner_dim // head_dim

        # 如果 cross-attn 也有 relative_attention_bias (T5 預設沒有，但某些變體可能有)
        # prune_relative_attention_bias(cross_attn, old_num_heads, cross_heads)

        # 刪除 mask
        del cross_attn.q.lora_mask
        del cross_attn.k.lora_mask

        layer_index_ff = 2  # decoder 的 FFN 在 block.layer[2]

    # ==================================================
    # (3) Feed Forward (DenseReluDense)
    # ==================================================
    ffn = block.layer[layer_index_ff].DenseReluDense
    prune_fp16_module(ffn.wi_0, ffn.wi_0.lora_mask, transpose=False)
    prune_fp16_module(ffn.wi_1, ffn.wi_1.lora_mask, transpose=False)

    # wo 的輸入維度對應 wi_0 的輸出
    prune_fp16_module(ffn.wo, ffn.wi_0.lora_mask, transpose=True)

    # 刪除 mask
    del ffn.wi_0.lora_mask
    del ffn.wi_1.lora_mask
    del ffn.wo.lora_mask

def prune_one_layer_t5(block, is_decoder=False, old_num_heads=16, head_dim=64):
    """
    block:     T5Block
    is_decoder: 若為 True，表示這是 decoder block，需要處理 cross-attn。
    old_num_heads:  剪枝前 heads 數量 (T5-large = 16)
    head_dim:       每個 head channel 數 (T5-large = 64)

    prune_fp16_module(module, mask, is_output_dim):
      你的剪枝函式，用來依照 lora_mask 拆 row/column。

    注意:
      - 這邊假設 mask 恰好對齊 head boundary，也就是說 channel_pruned % 64 == 0
      - 若你要做真正的 head-wise pruning，需要在生成 lora_mask 時就做「每個 head 對應 64 channels」的 block mask。
    """

    # ==================================================
    # (1) Self-Attention
    # ==================================================
    self_attn = block.layer[0].SelfAttention
    print(self_attn.__dict__)
    sys.exit()

    # 1.1) q, k, v
    prune_fp16_module(self_attn.q, self_attn.q.lora_mask, transpose=False)
    prune_fp16_module(self_attn.k, self_attn.k.lora_mask, transpose=False)
    prune_fp16_module(self_attn.v, self_attn.v.lora_mask, transpose=False)

    # 1.2) o
    prune_fp16_module(self_attn.o, self_attn.q.lora_mask, transpose=True)
    
    # 1.3) 更新 head 數
    inner_dim = int(self_attn.q.lora_mask.sum().item())  # 剩餘 channel 數
    self_attn.n_heads = inner_dim // head_dim
    self_attn.inner_dim = inner_dim

    # 1.4) 剪 relative_attention_bias (若有)
    prune_relative_attention_bias(self_attn, old_num_heads, self_attn.n_heads)

    # 1.5) 刪除 mask
    del self_attn.q.lora_mask
    del self_attn.k.lora_mask
    del self_attn.v.lora_mask
    del self_attn.o.lora_mask

    # ==================================================
    # (2) Decoder 才有的 CrossAttention (EncDecAttention)
    # ==================================================
    layer_index_ff = 1  # 預設 FF 在 block.layer[1] (encoder)
    if is_decoder:
        cross_attn = block.layer[1].EncDecAttention

        # q, k, v
        prune_fp16_module(cross_attn.q, cross_attn.q.lora_mask, transpose=False)
        prune_fp16_module(cross_attn.k, cross_attn.k.lora_mask, transpose=False)
        prune_fp16_module(cross_attn.v, cross_attn.v.lora_mask, transpose=False)

        # o
        prune_fp16_module(cross_attn.o, cross_attn.q.lora_mask, transpose=True)

        # 更新 head 數
        inner_dim = int(cross_attn.q.lora_mask.sum().item())
        cross_attn.n_heads = inner_dim // head_dim
        cross_attn.inner_dim = inner_dim

        # 如果 cross-attn 也有 relative_attention_bias (T5 預設沒有，但某些變體可能有)
        # prune_relative_attention_bias(cross_attn, old_num_heads, cross_heads)

        # 刪除 mask
        del cross_attn.q.lora_mask
        del cross_attn.k.lora_mask
        del cross_attn.v.lora_mask
        del cross_attn.o.lora_mask

        layer_index_ff = 2  # decoder 的 FFN 在 block.layer[2]

    # ==================================================
    # (3) Feed Forward (DenseReluDense)
    # ==================================================
    ffn = block.layer[layer_index_ff].DenseReluDense
    prune_fp16_module(ffn.wi_0, ffn.wi_0.lora_mask, transpose=False)
    prune_fp16_module(ffn.wi_1, ffn.wi_1.lora_mask, transpose=False)

    # wo 的輸入維度對應 wi_0 的輸出
    prune_fp16_module(ffn.wo, ffn.wi_0.lora_mask, transpose=True)

    # 刪除 mask
    del ffn.wi_0.lora_mask
    del ffn.wi_1.lora_mask
    del ffn.wo.lora_mask

def prune_t5(model):
    """
    針對一個 T5 模型 (Encoder + Decoder) 逐層做剪枝。
    注意：請確認你的 model.encoder.block / model.decoder.block 的屬性名稱，
    以及 block.layer[...] 裏面 submodule 的命名是否與上面示例一致！
    """
    # 1) Prune Encoder
    for i, block in enumerate(model.encoder.block):
        prune_one_layer_only_fnn_t5(block, is_decoder=False)

    
    # 2) Prune Decoder
    for i, block in enumerate(model.decoder.block):
        prune_one_layer_only_fnn_t5(block, is_decoder=True)

    print("Pruning completed for all applicable layers.")

def local_prune(model, s_dict, ratio, target_ratio):
    original_param_num = 0
    pruned_param_num = 0
    for name, module in model.named_modules():
        if _is_target_larer(module):
            original_param_num += np.prod(module.weight.shape)
            pruned_param_num += np.prod(module.weight.shape) * ratio
            is_attn = name.split('.')[-1] in pruning_groups['self_attn']
            if name.split('.')[-1] in pruning_groups['block']:
                continue
            name = ".".join(name.split('.')[:-1])
            if not hasattr(module, 'lora_mask'):
                continue
            if (1-module.lora_mask.mean()).item() >= target_ratio:
                continue
            total_num = module.lora_mask.numel()
            c_mask = module.lora_mask.data
            mask = torch.ones_like(c_mask)

            if is_attn:
                head_dim = module.out_features // NUM_ATTENTION_HEADS
                mask = mask.reshape(-1, head_dim)[:, 0]
                c_mask = c_mask.reshape(-1, head_dim)[:, 0]
                total_num /= head_dim
            need_prune_num = int(total_num * ratio)
            importance = s_dict[name] * c_mask
            can_prune = torch.argsort(importance)[:need_prune_num]
            mask[can_prune] = 0
            if is_attn:
                mask = (mask.new_ones(module.lora_mask.shape).reshape(-1, head_dim) * mask.unsqueeze(1)).reshape(-1)
            module.lora_mask.data = mask
        else:
            if hasattr(module, 'weight'):
                original_param_num += np.prod(module.weight.shape)
    print("pruned/original parameters number:{:3f}/{:3f}  ratio:{:3f}".format(pruned_param_num*1e-9,
                                                                               original_param_num*1e-9,
                                                                               pruned_param_num/original_param_num))

def schedule_sparsity_ratio(
    step,
    total_step,
    initial_warmup,
    final_warmup,
    initial_sparsity,
    final_sparsity,
):
    if step <= initial_warmup * total_step:
        sparsity = initial_sparsity
    elif step > (total_step - final_warmup * total_step):
        sparsity = final_sparsity
    else:
        spars_warmup_steps = initial_warmup * total_step
        spars_schedu_steps = (final_warmup + initial_warmup) * total_step
        mul_coeff = 1 - (step - spars_warmup_steps) / (total_step - spars_schedu_steps)
        sparsity = final_sparsity + (initial_sparsity - final_sparsity) * (mul_coeff ** 3)
    return sparsity

def prune_from_checkpoint(model):
    prune(model)

def print_trainable_parameters(model):
    total_params = 0
    trainable_params = 0
    for n, p in model.named_parameters():
        if p.requires_grad:
            trainable_params += p.numel()
        total_params += p.numel()
    print("total params:{}   trainable params:{}    ratio:{}".format(total_params * 1e-6, trainable_params * 1e-6, trainable_params / total_params))

def random_zero_out_weights(model, p=0.5):
    """
    將 model 內的所有參數，有 p 的機率隨機置 0。
    預設 p=0.5，表示約 50% 權重會被置為 0。
    """
    with torch.no_grad():  # 避免更新計算圖
        for name, param in model.named_parameters():
            # 如果不想動 bias，可以加一行: 
            # if 'bias' in name: continue
            
            # 建立與 param.data 同形狀的 mask，True 表示要保留；False 表示歸 0
            # 方式1: 用 torch.rand_like() < p 來生成布林 mask
            mask = (torch.rand_like(param) < (1 - p))
            
            # 方式2: 若要更直觀一點，可以先採用 Bernoulli
            # mask = torch.bernoulli((1 - p) * torch.ones_like(param)).bool()
            
            # 把 False 的位置全部置為 0
            param.data = param.data * mask

def init_sensitivity_dict_t5(model):
    sensitivity_record = {}
    for name, module in model.named_modules():
        if _is_target_larer(module):
            module_name = name.split('.')[-1]
            if module_name in pruning_groups_t5['self_attn']:
                head_dim = module.out_features // NUM_ATTENTION_HEADS
                groups = module.out_features // head_dim
            else:
                groups = module.out_features
            name = ".".join(name.split('.')[:-1])
            if name in sensitivity_record:
                continue
            sensitivity_record[name] = module.lora_A.weight.data.new_zeros(groups)
            # print(name, module, sensitivity_record[name].shape)
            
    return sensitivity_record
    
def update_sensitivity_dict_t5(model, s_dict, pruning_type):
    s_all = init_sensitivity_dict_t5(model)
    for name, module in model.named_modules():
        if _is_target_larer(module):
            is_attn = name.split('.')[-1] in pruning_groups_t5['self_attn']
            fan_in = name.split('.')[-1] in pruning_groups_t5['ffn_wo']

            s = compute_sensitivity(module, is_attn, pruning_type, fan_in)

            name = ".".join(name.split('.')[:-1])

            s_all[name] += s

    for name, imp in s_all.items():
        if torch.isnan(imp.sum()):
            return s_dict
    for name, imp in s_dict.items():
        s_dict[name] = imp * 0.9 + s_all[name] * 0.1
    return s_dict

def local_prune_t5(model, s_dict, ratio, target_ratio):
    original_param_num = 0
    pruned_param_num = 0
    for name, module in model.named_modules():
        if _is_target_larer(module):
            original_param_num += np.prod(module.weight.shape)
            pruned_param_num += np.prod(module.weight.shape) * ratio
            is_attn = name.split('.')[-1] in pruning_groups_t5['self_attn']
            if name.split('.')[-1] in pruning_groups_t5['ffn_wo']:
                continue
            name = ".".join(name.split('.')[:-1])
            if not hasattr(module, 'lora_mask'):
                continue
            if (1-module.lora_mask.mean()).item() >= target_ratio:
                continue

            total_num = module.lora_mask.numel()
            c_mask = module.lora_mask.data
            mask = torch.ones_like(c_mask)

            if is_attn:
                head_dim = module.out_features // NUM_ATTENTION_HEADS
                mask = mask.reshape(-1, head_dim)[:, 0]
                c_mask = c_mask.reshape(-1, head_dim)[:, 0]
                total_num /= head_dim
            need_prune_num = int(total_num * ratio)
            importance = s_dict[name] * c_mask
            can_prune = torch.argsort(importance)[:need_prune_num]
            mask[can_prune] = 0
            if is_attn:
                mask = (mask.new_ones(module.lora_mask.shape).reshape(-1, head_dim) * mask.unsqueeze(1)).reshape(-1)
            module.lora_mask.data = mask
        else:
            if hasattr(module, 'weight'):
                original_param_num += np.prod(module.weight.shape)
    
    # print("pruned/original parameters number:{:3f}/{:3f}  ratio:{:3f}".format(pruned_param_num*1e-9, original_param_num*1e-9, pruned_param_num/original_param_num))

    return pruned_param_num, original_param_num

def init_sensitivity_dict_t5_multi_task(model):
    """
    為多任務 T5 模型初始化敏感度 (sensitivity) 字典：
      sensitivity_record[name]["lora_A"]            -> 共享 lora_A 的敏感度資訊
      sensitivity_record[name]["lora_tasks_A"][t]   -> 該模組中每個任務的 A 權重敏感度
    """
    sensitivity_record = {}
    for full_name, module in model.named_modules():
        if _is_target_larer(module):
            module_name = full_name.split('.')[-1]
            
            if module_name in pruning_groups_t5['self_attn']:
                head_dim = module.out_features // NUM_ATTENTION_HEADS
                groups = module.out_features // head_dim
            else:
                groups = module.out_features
            
            name = ".".join(full_name.split('.')[:-1])
            
            if name in sensitivity_record:
                continue
                
            has_shared_A = hasattr(module, "lora_A") and (module.lora_A is not None)
            has_tasks_A = hasattr(module, "lora_tasks_A") and (module.lora_tasks_A is not None)

            if not has_shared_A and not has_tasks_A:
                continue

            sensitivity_record[name] = {}

            # 1) 共享 lora_A
            if has_shared_A:
                sensitivity_record[name]["lora_A"] = module.lora_A.weight.data.new_zeros(groups)
            else:
                # 也可以不放此 key，或放 None，看你需求
                sensitivity_record[name]["lora_A"] = None

            # 2) 多任務 A
            if has_tasks_A:
                sensitivity_record[name]["lora_tasks_A"] = {}
                for t in module.lora_tasks_A:
                    # 針對每個任務建立一個 zeros 張量
                    sensitivity_record[name]["lora_tasks_A"][t] = module.lora_tasks_A[t].weight.data.new_zeros(groups)
            else:
                sensitivity_record[name]["lora_tasks_A"] = {}

    return sensitivity_record

def update_sensitivity_dict_t5_multi_task(model, s_dict, pruning_type):
    """
    多任務 T5 的敏感度更新函式，會對每個自訂的 target layer，
    計算出 shared_lora & tasks_lora 的敏感度，並加到 s_all。
    最後把 s_all 用 0.9/0.1 的比例合併到 s_dict。
    """

    s_all = init_sensitivity_dict_t5_multi_task(model)

    # 2) 遍歷每個模組
    for full_name, module in model.named_modules():
        if _is_target_larer(module):

            is_attn = full_name.split('.')[-1] in pruning_groups_t5['self_attn']
            fan_in = full_name.split('.')[-1] in pruning_groups_t5['ffn_wo']

            sub_sens = compute_sensitivity_multi_task(module, is_attn, pruning_type, fan_in)

            name = ".".join(full_name.split('.')[:-1])

            if name not in s_all:
                continue

            if s_all[name]["lora_A"] is not None and sub_sens["lora_A"] is not None:
                s_all[name]["lora_A"] += sub_sens["lora_A"]

            for t, val in sub_sens["lora_tasks_A"].items():
                if t in s_all[name]["lora_tasks_A"]:
                    s_all[name]["lora_tasks_A"][t] += val

    for name, sub_dict in s_all.items():

        if sub_dict["lora_A"] is not None and torch.isnan(sub_dict["lora_A"].sum()):
            return s_dict

        for t, val in sub_dict["lora_tasks_A"].items():
            if torch.isnan(val.sum()):
                return s_dict

    # 5) 用 0.9/0.1 更新 s_dict
    #    s_dict[name]["lora_A"] = s_dict[name]["lora_A"] * 0.9 + s_all[name]["lora_A"] * 0.1
    #    同理 for tasks
    for name, sub_dict in s_dict.items():
        # shared lora_A
        if sub_dict["lora_A"] is not None and s_all[name]["lora_A"] is not None:
            sub_dict["lora_A"] = sub_dict["lora_A"] * 0.9 + s_all[name]["lora_A"] * 0.1

        # tasks
        for t, val in sub_dict["lora_tasks_A"].items():
            sub_dict["lora_tasks_A"][t] = val * 0.9 + s_all[name]["lora_tasks_A"][t] * 0.1

    return s_dict

def compute_sensitivity_multi_task(layer, is_attn, prune_metric='lora', transpose=False, norm=True):
    """
    多任務版本的敏感度計算:
      - 會同時對共享 lora_A,lora_B 跟多任務 lora_tasks_A[task],lora_tasks_B[task] 做計算
      - 回傳一個 dict:
         {
           "lora_A": Tensor or None,
           "lora_tasks_A": {
               <task>: Tensor,
               ...
           }
         }
      - 其中每個 Tensor 的 shape = [groups], 例如對 self_attn 會 reshape / sum across head_dim
    """

    # 準備回傳結構
    result = {
        "lora_A": None,
        "lora_tasks_A": {}
    }

    # 幫忙計算「單一分支」的敏感度
    def _compute_sub_sens(a_weight, b_weight, a_grad, b_grad, scaling, base_weight, is_attn):
        """
        根據 prune_metric 生成 grad、再與 (b@a * scaling + base_weight) 相乘，
        做 reshape (if is_attn) -> sum -> norm
        """
        if prune_metric == 'lora':
            # grad = (grad_b @ a + b @ grad_a - grad_b @ grad_a)
            grad = (b_grad @ a_weight) + (b_weight @ a_grad) - (b_grad @ a_grad)
        elif prune_metric == 'magnitude':
            grad = 1
        elif prune_metric == 'grad':
            grad = base_weight.grad
            if grad is None:
                # 若 grad 可能是 None => 設 0
                grad = torch.zeros_like(base_weight)
        else:
            raise NotImplementedError(f"Unknown prune_metric={prune_metric}")

        s = (grad * ((b_weight @ a_weight) * scaling + base_weight)).abs()
        if transpose:
            s = s.t()
        if is_attn:
            # 例如: head_dim = out_features // NUM_ATTENTION_HEADS
            head_dim = layer.out_features // NUM_ATTENTION_HEADS
            s = s.reshape(s.shape[0] // head_dim, -1)
        s = s.sum(1)
        if norm:
            s = s / (torch.linalg.norm(s) + 1e-8)
        return s

    # ------------- Shared LoRA -------------
    has_shared = (layer.lora_A is not None) and (layer.lora_B is not None) and (layer.lora_A.weight.grad is not None)
    if has_shared:
        a = layer.lora_A.weight.data
        b = layer.lora_B.weight.data
        grad_a = layer.lora_A.weight.grad
        grad_b = layer.lora_B.weight.grad

        # base_weight => layer.weight.data (若需要 scaled? 也可考慮 layer.state.SCB)
        base_weight = layer.weight.data
        s = _compute_sub_sens(a, b, grad_a, grad_b, layer.scaling, base_weight, is_attn)
        result["lora_A"] = s

    # ------------- Multi-Task LoRA -------------
    if hasattr(layer, "lora_tasks_A") and layer.lora_tasks_A is not None:
        for t in layer.lora_tasks_A:
            A_task = layer.lora_tasks_A[t]
            B_task = layer.lora_tasks_B[t]
            # 可能有些 task grad 為 None => 要檢查
            if (A_task.weight.grad is None) or (B_task.weight.grad is None):
                continue

            a = A_task.weight.data
            b = B_task.weight.data
            grad_a = A_task.weight.grad
            grad_b = B_task.weight.grad

            base_weight = layer.weight.data
            # 這裡假設 scaling 跟 shared 一樣，也可依需要定義 task-specific scaling
            s_task = _compute_sub_sens(a, b, grad_a, grad_b, layer.scaling, base_weight, is_attn)
            result["lora_tasks_A"][t] = s_task

    return result

def compute_sensitivity_multi_task_moe(layer, is_attn, prune_metric='lora', transpose=False, norm=True):
    """
    MoE Shared LoRA 版本的敏感度計算:
      - 會對 `num_shared_lora` 個共享 lora_A_list[i] / lora_B_list[i] 做計算
      - 回傳一個 dict:
         {
           "lora_A_list": [
               Tensor,  # lora_A_list[0] 的敏感度
               Tensor,  # lora_A_list[1] 的敏感度
               ...
           ]
         }
      - 其中每個 Tensor 的 shape = [groups]，例如對 self_attn 會 reshape / sum across head_dim
    """

    # **準備回傳結構**
    result = {
        "lora_A_list": []
    }

    # 幫忙計算「單一分支」的敏感度
    def _compute_sub_sens(a_weight, b_weight, a_grad, b_grad, scaling, base_weight, is_attn):
        """
        根據 prune_metric 生成 grad、再與 (b@a * scaling + base_weight) 相乘，
        做 reshape (if is_attn) -> sum -> norm
        """
        if prune_metric == 'lora':
            # grad = (grad_b @ a + b @ grad_a - grad_b @ grad_a)
            grad = (b_grad @ a_weight) + (b_weight @ a_grad) - (b_grad @ a_grad)
        elif prune_metric == 'magnitude':
            grad = 1
        elif prune_metric == 'grad':
            grad = base_weight.grad
            if grad is None:
                # 若 grad 可能是 None => 設 0
                grad = torch.zeros_like(base_weight)
        else:
            raise NotImplementedError(f"Unknown prune_metric={prune_metric}")

        s = (grad * ((b_weight @ a_weight) * scaling + base_weight)).abs()
        if transpose:
            s = s.t()
        if is_attn:
            # 例如: head_dim = out_features // NUM_ATTENTION_HEADS
            head_dim = layer.out_features // NUM_ATTENTION_HEADS
            s = s.reshape(s.shape[0] // head_dim, -1)
        s = s.sum(1)
        if norm:
            s = s / (torch.linalg.norm(s) + 1e-8)
        return s

    # ------------- Shared LoRA -------------
    has_shared = hasattr(layer, "lora_A_list") and (layer.lora_A_list is not None)
    
    if has_shared:
        for i in range(len(layer.lora_A_list)):  # 遍歷 `num_shared_lora`
            if layer.lora_A_list[i].weight.grad is None:
                result["lora_A_list"].append(None)
                continue

            a = layer.lora_A_list[i].weight.data
            b = layer.lora_B_list[i].weight.data
            grad_a = layer.lora_A_list[i].weight.grad
            grad_b = layer.lora_B_list[i].weight.grad

            # base_weight => layer.weight.data
            base_weight = layer.weight.data
            s = _compute_sub_sens(a, b, grad_a, grad_b, layer.scaling, base_weight, is_attn)
            result["lora_A_list"].append(s)

    return result

def compute_sensitivity_multi_task_clean(layer, is_attn, prune_metric='lora', transpose=False, norm=True):
    """
    多任務版本的敏感度計算:
      - 計算共享與 task-specific LoRA 的 channel-wise importance。
      - 回傳值中的所有 tensor 均建立在 CPU，以避免 GPU memory 壓力。
    """
    result = {
        "lora_A": None,
        "lora_tasks_A": {}
    }

    def _compute_sub_sens(a_weight, b_weight, a_grad, b_grad, scaling, base_weight, is_attn):
        if prune_metric == 'lora':
            grad = (b_grad @ a_weight) + (b_weight @ a_grad) - (b_grad @ a_grad)
        elif prune_metric == 'magnitude':
            grad = 1
        elif prune_metric == 'grad':
            grad = base_weight.grad
            if grad is None:
                grad = torch.zeros_like(base_weight)
        else:
            raise NotImplementedError(f"Unknown prune_metric={prune_metric}")

        s = (grad * ((b_weight @ a_weight) * scaling + base_weight)).abs()

        if transpose:
            s = s.t()
        if is_attn:
            head_dim = layer.out_features // NUM_ATTENTION_HEADS
            s = s.reshape(s.shape[0] // head_dim, -1)
        s = s.sum(1)
        if norm:
            s = s / (torch.linalg.norm(s) + 1e-8)

        return s.cpu()  # ✅ 將結果移到 CPU，節省 GPU 記憶體

    # === Shared LoRA ===
    has_shared = (layer.lora_A is not None) and (layer.lora_B is not None) and (layer.lora_A.weight.grad is not None)
    if has_shared:
        a = layer.lora_A.weight.data
        b = layer.lora_B.weight.data
        grad_a = layer.lora_A.weight.grad
        grad_b = layer.lora_B.weight.grad
        base_weight = layer.weight.data
        s = _compute_sub_sens(a, b, grad_a, grad_b, layer.scaling, base_weight, is_attn)
        result["lora_A"] = s

    # === Task-specific LoRA ===
    if hasattr(layer, "lora_tasks_A") and layer.lora_tasks_A is not None:
        for t in layer.lora_tasks_A:
            A_task = layer.lora_tasks_A[t]
            B_task = layer.lora_tasks_B[t]

            if A_task.weight.grad is None or B_task.weight.grad is None:
                continue

            a = A_task.weight.data
            b = B_task.weight.data
            grad_a = A_task.weight.grad
            grad_b = B_task.weight.grad
            base_weight = layer.weight.data

            s_task = _compute_sub_sens(a, b, grad_a, grad_b, layer.scaling, base_weight, is_attn)
            result["lora_tasks_A"][t] = s_task

    return result

def local_prune_t5_multi_task(model, s_dict, ratio, target_ratio):
    original_param_num = 0
    pruned_param_num = 0

    # 你可以在這邊自訂加權係數
    alpha_shared = 3.0
    alpha_cur = 2.0
    alpha_others = 1.0

    for full_name, module in model.named_modules():
        if _is_target_larer(module):
            original_param_num += np.prod(module.weight.shape)
            pruned_param_num += np.prod(module.weight.shape) * ratio

            is_attn = full_name.split('.')[-1] in pruning_groups_t5['self_attn']
            # 如果是 ff WO 層，可能跳過
            if full_name.split('.')[-1] in pruning_groups_t5['ffn_wo']:
                continue

            # 把最後一段名稱拿掉
            name = ".".join(full_name.split('.')[:-1])
            if not hasattr(module, 'lora_mask'):
                continue

            # 若已有足夠 pruning 比例，就不再 prune
            if (1 - module.lora_mask.mean()).item() >= target_ratio:
                continue

            total_num = module.lora_mask.numel()
            c_mask = module.lora_mask.data
            mask = torch.ones_like(c_mask)

            if is_attn:
                head_dim = module.out_features // NUM_ATTENTION_HEADS
                # 只看第 0 個 head 來算 importance
                mask = mask.reshape(-1, head_dim)[:, 0]
                c_mask = c_mask.reshape(-1, head_dim)[:, 0]
                total_num /= head_dim

            need_prune_num = int(total_num * ratio)

            # ---- 1) 取得該層對應的敏感度 s_dict[name] ----
            # s_dict[name] 結構: {"lora_A": <Tensor>, "lora_tasks_A": {task: <Tensor>}}
            if name not in s_dict:
                # 如果沒紀錄就跳過
                continue
            sub_sens = s_dict[name]

            # ---- 2) 計算 importance => shared_lora 權重最高, cur_task 次高, others 最低 ----
            importance = torch.zeros_like(sub_sens["lora_A"]) if sub_sens["lora_A"] is not None else None

            # 先加 shared_lora
            if sub_sens["lora_A"] is not None and importance is not None:
                # importance = alpha_shared * sub_sens["lora_A"]
                importance = alpha_shared * sub_sens["lora_A"].clone()
            else:
                # 如果 shared_lora_A 是 None，那就另建 zero tensor
                # 這裡以 c_mask 為依據
                importance = torch.zeros_like(c_mask)

            # 再看多任務 A
            # 檢查 module 是否有 cur_task
            # （若你在 set_current_task 已經設好了 module.cur_task）
            cur_task = getattr(module, "cur_task", None)
            if "lora_tasks_A" in sub_sens:
                for t, val in sub_sens["lora_tasks_A"].items():
                    if val is None:
                        continue
                    if t == cur_task:
                        importance += alpha_cur * val
                    else:
                        importance += alpha_others * val
            # 這樣就確保 shared_lora > cur_task > 其他任務

            # 最後乘上 c_mask，避免已經被 prune 的維度再度參與
            importance *= c_mask

            # ---- 3) 排序拿最小的 need_prune_num 個維度把 mask 設為 0 ----
            can_prune = torch.argsort(importance)[:need_prune_num]
            mask[can_prune] = 0

            # 如果是 attn，要 reshape 回去
            if is_attn:
                # mask => shape = [#heads], 需還原
                new_mask = mask.new_ones(module.lora_mask.shape)
                # new_mask shape = [total_heads, head_dim]
                new_mask = new_mask.reshape(-1, head_dim)
                # broadcast mask.unsqueeze(1) => shape [#heads, 1]
                new_mask = new_mask * mask.unsqueeze(1)
                new_mask = new_mask.reshape(-1)
                module.lora_mask.data = new_mask
            else:
                module.lora_mask.data = mask

        else:
            # 如果不是 _is_target_larer(mod)，檢查是否有 base weight
            if hasattr(module, 'weight'):
                original_param_num += np.prod(module.weight.shape)

    # print("pruned/original parameters number:{:3f}/{:3f}  ratio:{:3f}".format(
    #     pruned_param_num*1e-9,
    #     original_param_num*1e-9,
    #     pruned_param_num/original_param_num
    # ))

    return pruned_param_num, original_param_num

def local_prune_t5_multi_task_with_task_sensitivity(model, s_dict, ratio, target_ratio, task_acc_dict, task_acc_change_dict):
    original_param_num = 0
    pruned_param_num = 0

    # 針對 shared LoRA 的 alpha
    shared_acc_changes = list(task_acc_change_dict.values())
    if shared_acc_changes:
        std_acc_change = np.std(shared_acc_changes)
        alpha_shared = 3.0 + 2.0 * std_acc_change  # 若變異數大，則 shared 影響較大
    else:
        alpha_shared = 3.0

    # 針對每個 task 動態調整 alpha
    alpha_task_dict = {}
    for task, acc in task_acc_dict.items():
        acc_change = task_acc_change_dict.get(task, 0.0)
        if acc < 0.6:  # 如果該任務準確率低，給高 alpha
            alpha_task_dict[task] = 3.0
        elif acc_change > 0.1:  # 如果準確率變化大，保留更多參數
            alpha_task_dict[task] = 2.5
        else:
            alpha_task_dict[task] = 1.5  # 否則用較低的 alpha

    for full_name, module in model.named_modules():
        if _is_target_larer(module):
            original_param_num += np.prod(module.weight.shape)
            pruned_param_num += np.prod(module.weight.shape) * ratio

            is_attn = full_name.split('.')[-1] in pruning_groups_t5['self_attn']
            if full_name.split('.')[-1] in pruning_groups_t5['ffn_wo']:
                continue

            name = ".".join(full_name.split('.')[:-1])
            if not hasattr(module, 'lora_mask'):
                continue

            if (1 - module.lora_mask.mean()).item() >= target_ratio:
                continue

            total_num = module.lora_mask.numel()
            c_mask = module.lora_mask.data
            mask = torch.ones_like(c_mask)

            if is_attn:
                head_dim = module.out_features // NUM_ATTENTION_HEADS
                mask = mask.reshape(-1, head_dim)[:, 0]
                c_mask = c_mask.reshape(-1, head_dim)[:, 0]
                total_num /= head_dim

            need_prune_num = int(total_num * ratio)

            if name not in s_dict:
                continue
            sub_sens = s_dict[name]

            importance = torch.zeros_like(sub_sens["lora_A"]) if sub_sens["lora_A"] is not None else None

            if sub_sens["lora_A"] is not None and importance is not None:
                importance = alpha_shared * sub_sens["lora_A"].clone()
            else:
                importance = torch.zeros_like(c_mask)

            cur_task = getattr(module, "cur_task", None)
            if "lora_tasks_A" in sub_sens:
                for t, val in sub_sens["lora_tasks_A"].items():
                    if val is None:
                        continue
                    alpha_task = alpha_task_dict.get(t, 1.0)  # 取對應任務的 alpha
                    importance += alpha_task * val

            importance *= c_mask

            can_prune = torch.argsort(importance)[:need_prune_num]
            mask[can_prune] = 0

            if is_attn:
                new_mask = mask.new_ones(module.lora_mask.shape)
                new_mask = new_mask.reshape(-1, head_dim)
                new_mask = new_mask * mask.unsqueeze(1)
                new_mask = new_mask.reshape(-1)
                module.lora_mask.data = new_mask
            else:
                module.lora_mask.data = mask

        else:
            if hasattr(module, 'weight'):
                original_param_num += np.prod(module.weight.shape)

    return pruned_param_num, original_param_num

def convert_name_vit(full_name):
    # 從 full_name 中找出 layer.數字
    # 例如 full_name = "vit.base_model.model.encoder.layer.11.attention..."
    match = re.search(r'layer\.(\d+)', full_name)
    if match:
        layer_num = match.group(1)
    else:
        layer_num = 'X'

    if 'attention' in full_name:
        # 改成 "11.attention" 之類
        name = f"{layer_num}.attention"
    else:
        # 否則就取為 "11.ffn"
        name = f"{layer_num}.ffn"
    return name

def convert_name_swin(full_name):
    """
    將 Swin 模型中類似 'encoder.layers.2.blocks.1.attention.self.query'
    轉換為 '2.1.attention' 或 '2.1.ffn' 等形式
    """
    # 取出 layer 和 block 編號
    match = re.search(r'layers\.(\d+)\.blocks\.(\d+)', full_name)
    if match:
        layer_num = match.group(1)
        block_num = match.group(2)
    else:
        layer_num = 'X'
        block_num = 'Y'

    if 'attention' in full_name:
        name = f"{layer_num}.{block_num}.attention"
    else:
        name = f"{layer_num}.{block_num}.ffn"
    return name

def find_layer(name, pattern="encoder.layer"):
    match = re.search(rf"{pattern}\.(\d+)", name)  # 找出層的索引
    layer_idx = -1
    if match:
        layer_idx = int(match.group(1))
    return layer_idx

def init_sensitivity_dict_vit_multi_task(model):
    """
    為多任務 ViT 模型初始化敏感度 (sensitivity) 字典。
    只要是 MultiTaskLinearCustom，就會在字典中建立：
      sensitivity_record[name]["lora_A"]            -> 共享 lora_A 的敏感度 (一個 1D 張量)
      sensitivity_record[name]["lora_tasks_A"][t]   -> 該模組中每個任務的 lora_tasks_A[t] 敏感度 (同樣是 1D 張量)
    """
    sensitivity_record = {}
    for full_name, module in model.named_modules():
        if _is_target_larer(module):
            module_name = full_name.split('.')[-1]
            
            if module_name in pruning_groups_vit['self_attn']:
                head_dim = module.out_features // NUM_ATTENTION_HEADS
                groups = module.out_features // head_dim
            else:
                groups = module.out_features
            
            name = convert_name_vit(full_name)
            
            if name in sensitivity_record:
                continue
                
            has_shared_A = hasattr(module, "lora_A") and (module.lora_A is not None)
            has_tasks_A = hasattr(module, "lora_tasks_A") and (module.lora_tasks_A is not None)

            if not has_shared_A and not has_tasks_A:
                continue

            sensitivity_record[name] = {}

            # 1) 共享 lora_A
            if has_shared_A:
                sensitivity_record[name]["lora_A"] = module.lora_A.weight.data.new_zeros(groups)
            else:
                # 也可以不放此 key，或放 None，看你需求
                sensitivity_record[name]["lora_A"] = None

            # 2) 多任務 A
            if has_tasks_A:
                sensitivity_record[name]["lora_tasks_A"] = {}
                for t in module.lora_tasks_A:
                    # 針對每個任務建立一個 zeros 張量
                    sensitivity_record[name]["lora_tasks_A"][t] = module.lora_tasks_A[t].weight.data.new_zeros(groups)
            else:
                sensitivity_record[name]["lora_tasks_A"] = {}

    return sensitivity_record

def update_sensitivity_dict_vit_multi_task(model, s_dict, pruning_type):
    """
    多任務 VIT 的敏感度更新函式，會對每個自訂的 target layer，
    計算出 shared_lora & tasks_lora 的敏感度，並加到 s_all。
    最後把 s_all 用 0.9/0.1 的比例合併到 s_dict。
    """

    USE_CHANNELWISE_NORM = False
    USE_SOFTMAX_FOR_NORM = False

    s_all = init_sensitivity_dict_vit_multi_task(model)

    # 2) 遍歷每個模組
    for full_name, module in model.named_modules():
        if _is_target_larer(module):

            # is_attn = full_name.split('.')[-1] in pruning_groups_t5['self_attn']
            # fan_in = full_name.split('.')[-1] in pruning_groups_t5['ffn_wo']

            is_attn = False
            fan_in = False

            for attn_item in pruning_groups_vit['self_attn']:
                if attn_item in full_name:
                    is_attn = True
            
            for fan_in_item in pruning_groups_vit['ffn_wo']:
                if fan_in_item in full_name:
                    fan_in = True

            sub_sens = compute_sensitivity_multi_task(module, is_attn, pruning_type, fan_in)

            name = convert_name_vit(full_name)

            # === (可選) 用 LoRA 權重的 norm 乘上 sensitivity（channel-wise）
            if USE_CHANNELWISE_NORM:
                
                norm_scores = {}

                # # shared LoRA
                # if hasattr(module, "lora_A") and hasattr(module, "lora_B") and sub_sens["lora_A"] is not None:
                #     try:
                #         norm_scores["shared"] = (
                #             torch.norm(module.lora_A.weight, p='fro').detach() *
                #             torch.norm(module.lora_B.weight, p='fro').detach()
                #         )
                #     except Exception as e:
                #         print(f"[WARN] Skip norm scaling shared_lora: {e}")

                # task-specific LoRA（修正成從 ModuleDict 中抓）
                if hasattr(module, "lora_tasks_A") and hasattr(module, "lora_tasks_B") and "lora_tasks_A" in sub_sens:
                    for task in sub_sens["lora_tasks_A"]:
                        if sub_sens["lora_tasks_A"][task] is None:
                            continue
                        try:
                            A = module.lora_tasks_A[task]
                            B = module.lora_tasks_B[task]
                            norm_scores[task] = (
                                torch.norm(A.weight, p='fro').detach() *
                                torch.norm(B.weight, p='fro').detach()
                            )
                        except Exception as e:
                            print(f"[WARN] Skip norm scaling task_lora {task}: {e}")

                # 取出 norm 值並做 softmax（或直接使用原始 norm 值）
                if len(norm_scores) > 0:
                    keys, values = zip(*norm_scores.items())
                    norm_tensor = torch.stack(values)

                    if USE_SOFTMAX_FOR_NORM:
                        norm_tensor = torch.softmax(norm_tensor, dim=0)

                    norm_dict = {k: v for k, v in zip(keys, norm_tensor)}

                    # # 對 shared 乘上 norm
                    # if "shared" in norm_dict and sub_sens["lora_A"] is not None:
                    #     sub_sens["lora_A"] = sub_sens["lora_A"] * norm_dict["shared"]

                    # 對 task-specific 乘上 norm
                    for t in sub_sens["lora_tasks_A"]:
                        if sub_sens["lora_tasks_A"][t] is None:
                            continue
                        if t in norm_dict:
                            sub_sens["lora_tasks_A"][t] = sub_sens["lora_tasks_A"][t] * norm_dict[t]

            if name not in s_all:
                continue

            if s_all[name]["lora_A"] is not None and sub_sens["lora_A"] is not None:
                s_all[name]["lora_A"] += sub_sens["lora_A"]

            for t, val in sub_sens["lora_tasks_A"].items():
                if t in s_all[name]["lora_tasks_A"]:
                    s_all[name]["lora_tasks_A"][t] += val

    for name, sub_dict in s_all.items():

        if sub_dict["lora_A"] is not None and torch.isnan(sub_dict["lora_A"].sum()):
            return s_dict

        for t, val in sub_dict["lora_tasks_A"].items():
            if torch.isnan(val.sum()):
                return s_dict

    # 5) 用 0.9/0.1 更新 s_dict
    #    s_dict[name]["lora_A"] = s_dict[name]["lora_A"] * 0.9 + s_all[name]["lora_A"] * 0.1
    #    同理 for tasks
    for name, sub_dict in s_dict.items():
        # shared lora_A
        if sub_dict["lora_A"] is not None and s_all[name]["lora_A"] is not None:
            sub_dict["lora_A"] = sub_dict["lora_A"] * 0.9 + s_all[name]["lora_A"] * 0.1

        # tasks
        for t, val in sub_dict["lora_tasks_A"].items():
            sub_dict["lora_tasks_A"][t] = val * 0.9 + s_all[name]["lora_tasks_A"][t] * 0.1

    return s_dict

def local_prune_vit_multi_task(model, s_dict, ratio, target_ratio, shared_lora_weights_dict, specific_lora_weights_dict):
    original_param_num = 0
    pruned_param_num = 0

    for full_name, module in model.named_modules():
        if _is_target_larer(module):
            original_param_num += np.prod(module.weight.shape)
            pruned_param_num += np.prod(module.weight.shape) * ratio

            # is_attn = full_name.split('.')[-1] in pruning_groups_t5['self_attn']
            # # 如果是 ff WO 層，可能跳過
            # if full_name.split('.')[-1] in pruning_groups_t5['ffn_wo']:
            #     continue

            is_attn = False
            fan_in = False

            for attn_item in pruning_groups_vit['self_attn']:
                if attn_item in full_name:
                    is_attn = True
            
            for fan_in_item in pruning_groups_vit['ffn_wo']:
                if fan_in_item in full_name:
                    fan_in = True
            if fan_in:
                continue

            # 把最後一段名稱拿掉
            # name = ".".join(full_name.split('.')[:-1])

            name = convert_name_vit(full_name)
            layer_idx = find_layer(full_name)

            if not hasattr(module, 'lora_mask'):
                continue

            # 若已有足夠 pruning 比例，就不再 prune
            if (1 - module.lora_mask.mean()).item() >= target_ratio:
                continue

            total_num = module.lora_mask.numel()
            c_mask = module.lora_mask.data
            mask = torch.ones_like(c_mask)

            if is_attn:
                head_dim = module.out_features // NUM_ATTENTION_HEADS
                # 只看第 0 個 head 來算 importance
                mask = mask.reshape(-1, head_dim)[:, 0]
                c_mask = c_mask.reshape(-1, head_dim)[:, 0]
                total_num /= head_dim

            need_prune_num = int(total_num * ratio)

            # ---- 1) 取得該層對應的敏感度 s_dict[name] ----
            # s_dict[name] 結構: {"lora_A": <Tensor>, "lora_tasks_A": {task: <Tensor>}}
            if name not in s_dict:
                # 如果沒紀錄就跳過
                continue
            sub_sens = s_dict[name]

            # === [2] 直接使用 shared/specific weight（不做 1 - weight）===
            alpha_shared = 1.0  # fallback
            alpha_task_specific = {}

            if layer_idx in shared_lora_weights_dict:
                task_weights = shared_lora_weights_dict[layer_idx]
                alpha_shared = sum(
                    v.mean().item() if isinstance(v, torch.Tensor) else float(v)
                    for v in task_weights.values()
                )

            if layer_idx in specific_lora_weights_dict:
                specific_weights = specific_lora_weights_dict[layer_idx]
                alpha_task_specific = {
                    t: (v.mean().item() if isinstance(v, torch.Tensor) else float(v))
                    for t, v in specific_weights.items()
                }
            else:
                alpha_task_specific = {
                    t: 0.0 for t in sub_sens.get("lora_tasks_A", {})
                }
            
            # print(alpha_shared, alpha_task_specific)

            # ---- 2) 計算 importance => shared_lora 權重最高, cur_task 次高, others 最低 ----
            importance = torch.zeros_like(sub_sens["lora_A"]) if sub_sens["lora_A"] is not None else None

            # # 先加 shared_lora
            # if sub_sens["lora_A"] is not None and importance is not None:
            #     # importance = alpha_shared * sub_sens["lora_A"]
            #     importance = alpha_shared * sub_sens["lora_A"].clone()
            # else:
            #     # 如果 shared_lora_A 是 None，那就另建 zero tensor
            #     # 這裡以 c_mask 為依據
            #     importance = torch.zeros_like(c_mask)

            # # 再看多任務 A
            # # 檢查 module 是否有 cur_task
            # # （若你在 set_current_task 已經設好了 module.cur_task）
            # cur_task = getattr(module, "cur_task", None)
            # if "lora_tasks_A" in sub_sens:
            #     for t, val in sub_sens["lora_tasks_A"].items():
            #         if val is None:
            #             continue
            #         if t == cur_task:
            #             importance += alpha_cur * val
            #         else:
            #             importance += alpha_others * val
            # # 這樣就確保 shared_lora > cur_task > 其他任務

            # === [3] 計算 importance（shared + task-specific）===
            if sub_sens["lora_A"] is not None:
                importance = alpha_shared * sub_sens["lora_A"].clone()
            else:
                importance = torch.zeros_like(c_mask)

            if "lora_tasks_A" in sub_sens:
                for t, val in sub_sens["lora_tasks_A"].items():
                    if val is None:
                        continue
                    alpha_t = alpha_task_specific.get(t, 1.0)
                    importance += alpha_t * val

            # 最後乘上 c_mask，避免已經被 prune 的維度再度參與
            importance *= c_mask

            # ---- 3) 排序拿最小的 need_prune_num 個維度把 mask 設為 0 ----
            can_prune = torch.argsort(importance)[:need_prune_num]
            mask[can_prune] = 0

            # 如果是 attn，要 reshape 回去
            if is_attn:
                # mask => shape = [#heads], 需還原
                new_mask = mask.new_ones(module.lora_mask.shape)
                # new_mask shape = [total_heads, head_dim]
                new_mask = new_mask.reshape(-1, head_dim)
                # broadcast mask.unsqueeze(1) => shape [#heads, 1]
                new_mask = new_mask * mask.unsqueeze(1)
                new_mask = new_mask.reshape(-1)
                module.lora_mask.data = new_mask
            else:
                module.lora_mask.data = mask

        else:
            # 如果不是 _is_target_larer(mod)，檢查是否有 base weight
            if hasattr(module, 'weight'):
                original_param_num += np.prod(module.weight.shape)

    # print("pruned/original parameters number:{:3f}/{:3f}  ratio:{:3f}".format(
    #     pruned_param_num*1e-9,
    #     original_param_num*1e-9,
    #     pruned_param_num/original_param_num
    # ))

    return pruned_param_num, original_param_num

def init_sensitivity_dict_swin_multi_task(model):
    """
    為多任務 Swin 模型初始化敏感度 (sensitivity) 字典。
    只要是 MultiTaskLinearCustom，就會在字典中建立：
      sensitivity_record[name]["lora_A"]            -> 共享 lora_A 的敏感度 (一個 1D 張量)
      sensitivity_record[name]["lora_tasks_A"][t]   -> 該模組中每個任務的 lora_tasks_A[t] 敏感度 (同樣是 1D 張量)
    """
    sensitivity_record = {}
    for full_name, module in model.named_modules():
        if _is_target_larer(module):
            module_name = full_name.split('.')[-1]
            # print(full_name)
            
            if module_name in pruning_groups_vit['self_attn']:
                head_dim = module.out_features // NUM_ATTENTION_HEADS
                groups = module.out_features // head_dim
            else:
                groups = module.out_features
            
            name = convert_name_swin(full_name)
            
            if name in sensitivity_record:
                continue
                
            has_shared_A = hasattr(module, "lora_A") and (module.lora_A is not None)
            has_tasks_A = hasattr(module, "lora_tasks_A") and (module.lora_tasks_A is not None)

            if not has_shared_A and not has_tasks_A:
                continue

            sensitivity_record[name] = {}

            # 1) 共享 lora_A
            if has_shared_A:
                sensitivity_record[name]["lora_A"] = module.lora_A.weight.data.new_zeros(groups)
            else:
                # 也可以不放此 key，或放 None，看你需求
                sensitivity_record[name]["lora_A"] = None

            # 2) 多任務 A
            if has_tasks_A:
                sensitivity_record[name]["lora_tasks_A"] = {}
                for t in module.lora_tasks_A:
                    # 針對每個任務建立一個 zeros 張量
                    sensitivity_record[name]["lora_tasks_A"][t] = module.lora_tasks_A[t].weight.data.new_zeros(groups)
            else:
                sensitivity_record[name]["lora_tasks_A"] = {}

    return sensitivity_record

def update_sensitivity_dict_swin_multi_task(model, s_dict, pruning_type):
    """
    多任務 Swin 的敏感度更新函式，會對每個自訂的 target layer，
    計算出 shared_lora & tasks_lora 的敏感度，並加到 s_all。
    最後把 s_all 用 0.9/0.1 的比例合併到 s_dict。
    """

    USE_CHANNELWISE_NORM = False
    USE_SOFTMAX_FOR_NORM = False

    s_all = init_sensitivity_dict_swin_multi_task(model)

    # 2) 遍歷每個模組
    for full_name, module in model.named_modules():
        if _is_target_larer(module):

            # is_attn = full_name.split('.')[-1] in pruning_groups_t5['self_attn']
            # fan_in = full_name.split('.')[-1] in pruning_groups_t5['ffn_wo']

            is_attn = False
            fan_in = False

            for attn_item in pruning_groups_vit['self_attn']:
                if attn_item in full_name:
                    is_attn = True
            
            for fan_in_item in pruning_groups_vit['ffn_wo']:
                if fan_in_item in full_name:
                    fan_in = True

            sub_sens = compute_sensitivity_multi_task(module, is_attn, pruning_type, fan_in)

            name = convert_name_swin(full_name)

            # === (可選) 用 LoRA 權重的 norm 乘上 sensitivity（channel-wise）
            if USE_CHANNELWISE_NORM:
                
                norm_scores = {}

                # # shared LoRA
                # if hasattr(module, "lora_A") and hasattr(module, "lora_B") and sub_sens["lora_A"] is not None:
                #     try:
                #         norm_scores["shared"] = (
                #             torch.norm(module.lora_A.weight, p='fro').detach() *
                #             torch.norm(module.lora_B.weight, p='fro').detach()
                #         )
                #     except Exception as e:
                #         print(f"[WARN] Skip norm scaling shared_lora: {e}")

                # task-specific LoRA（修正成從 ModuleDict 中抓）
                if hasattr(module, "lora_tasks_A") and hasattr(module, "lora_tasks_B") and "lora_tasks_A" in sub_sens:
                    for task in sub_sens["lora_tasks_A"]:
                        if sub_sens["lora_tasks_A"][task] is None:
                            continue
                        try:
                            A = module.lora_tasks_A[task]
                            B = module.lora_tasks_B[task]
                            norm_scores[task] = (
                                torch.norm(A.weight, p='fro').detach() *
                                torch.norm(B.weight, p='fro').detach()
                            )
                        except Exception as e:
                            print(f"[WARN] Skip norm scaling task_lora {task}: {e}")

                # 取出 norm 值並做 softmax（或直接使用原始 norm 值）
                if len(norm_scores) > 0:
                    keys, values = zip(*norm_scores.items())
                    norm_tensor = torch.stack(values)

                    if USE_SOFTMAX_FOR_NORM:
                        norm_tensor = torch.softmax(norm_tensor, dim=0)

                    norm_dict = {k: v for k, v in zip(keys, norm_tensor)}

                    # # 對 shared 乘上 norm
                    # if "shared" in norm_dict and sub_sens["lora_A"] is not None:
                    #     sub_sens["lora_A"] = sub_sens["lora_A"] * norm_dict["shared"]

                    # 對 task-specific 乘上 norm
                    for t in sub_sens["lora_tasks_A"]:
                        if sub_sens["lora_tasks_A"][t] is None:
                            continue
                        if t in norm_dict:
                            sub_sens["lora_tasks_A"][t] = sub_sens["lora_tasks_A"][t] * norm_dict[t]

            if name not in s_all:
                continue

            if s_all[name]["lora_A"] is not None and sub_sens["lora_A"] is not None:
                s_all[name]["lora_A"] += sub_sens["lora_A"]

            for t, val in sub_sens["lora_tasks_A"].items():
                if t in s_all[name]["lora_tasks_A"]:
                    s_all[name]["lora_tasks_A"][t] += val

    for name, sub_dict in s_all.items():

        if sub_dict["lora_A"] is not None and torch.isnan(sub_dict["lora_A"].sum()):
            return s_dict

        for t, val in sub_dict["lora_tasks_A"].items():
            if torch.isnan(val.sum()):
                return s_dict

    # 5) 用 0.9/0.1 更新 s_dict
    #    s_dict[name]["lora_A"] = s_dict[name]["lora_A"] * 0.9 + s_all[name]["lora_A"] * 0.1
    #    同理 for tasks
    for name, sub_dict in s_dict.items():
        # shared lora_A
        if sub_dict["lora_A"] is not None and s_all[name]["lora_A"] is not None:
            sub_dict["lora_A"] = sub_dict["lora_A"] * 0.9 + s_all[name]["lora_A"] * 0.1

        # tasks
        for t, val in sub_dict["lora_tasks_A"].items():
            sub_dict["lora_tasks_A"][t] = val * 0.9 + s_all[name]["lora_tasks_A"][t] * 0.1

    return s_dict

def local_prune_swin_multi_task(model, s_dict, ratio, target_ratio, shared_lora_weights_dict, specific_lora_weights_dict):
    original_param_num = 0
    pruned_param_num = 0

    for full_name, module in model.named_modules():
        if _is_target_larer(module):
            original_param_num += np.prod(module.weight.shape)
            pruned_param_num += np.prod(module.weight.shape) * ratio

            # is_attn = full_name.split('.')[-1] in pruning_groups_t5['self_attn']
            # # 如果是 ff WO 層，可能跳過
            # if full_name.split('.')[-1] in pruning_groups_t5['ffn_wo']:
            #     continue

            is_attn = False
            fan_in = False

            for attn_item in pruning_groups_vit['self_attn']:
                if attn_item in full_name:
                    is_attn = True
            
            for fan_in_item in pruning_groups_vit['ffn_wo']:
                if fan_in_item in full_name:
                    fan_in = True

            if fan_in:
                continue

            # 把最後一段名稱拿掉
            # name = ".".join(full_name.split('.')[:-1])

            name = convert_name_swin(full_name)
            layer_idx = find_layer(full_name)

            if not hasattr(module, 'lora_mask'):
                continue

            # 若已有足夠 pruning 比例，就不再 prune
            if (1 - module.lora_mask.mean()).item() >= target_ratio:
                continue

            total_num = module.lora_mask.numel()
            c_mask = module.lora_mask.data
            mask = torch.ones_like(c_mask)

            if is_attn:
                head_dim = module.out_features // NUM_ATTENTION_HEADS
                # 只看第 0 個 head 來算 importance
                mask = mask.reshape(-1, head_dim)[:, 0]
                c_mask = c_mask.reshape(-1, head_dim)[:, 0]
                total_num /= head_dim

            need_prune_num = int(total_num * ratio)

            # ---- 1) 取得該層對應的敏感度 s_dict[name] ----
            # s_dict[name] 結構: {"lora_A": <Tensor>, "lora_tasks_A": {task: <Tensor>}}
            if name not in s_dict:
                # 如果沒紀錄就跳過
                continue
            sub_sens = s_dict[name]

            # === [2] 直接使用 shared/specific weight（不做 1 - weight）===
            alpha_shared = 1.0  # fallback
            alpha_task_specific = {}

            if layer_idx in shared_lora_weights_dict:
                task_weights = shared_lora_weights_dict[layer_idx]
                alpha_shared = sum(
                    v.mean().item() if isinstance(v, torch.Tensor) else float(v)
                    for v in task_weights.values()
                )

            if layer_idx in specific_lora_weights_dict:
                specific_weights = specific_lora_weights_dict[layer_idx]
                alpha_task_specific = {
                    t: (v.mean().item() if isinstance(v, torch.Tensor) else float(v))
                    for t, v in specific_weights.items()
                }
            else:
                alpha_task_specific = {
                    t: 0.0 for t in sub_sens.get("lora_tasks_A", {})
                }
            
            # print(alpha_shared, alpha_task_specific)

            # ---- 2) 計算 importance => shared_lora 權重最高, cur_task 次高, others 最低 ----
            importance = torch.zeros_like(sub_sens["lora_A"]) if sub_sens["lora_A"] is not None else None

            # # 先加 shared_lora
            # if sub_sens["lora_A"] is not None and importance is not None:
            #     # importance = alpha_shared * sub_sens["lora_A"]
            #     importance = alpha_shared * sub_sens["lora_A"].clone()
            # else:
            #     # 如果 shared_lora_A 是 None，那就另建 zero tensor
            #     # 這裡以 c_mask 為依據
            #     importance = torch.zeros_like(c_mask)

            # # 再看多任務 A
            # # 檢查 module 是否有 cur_task
            # # （若你在 set_current_task 已經設好了 module.cur_task）
            # cur_task = getattr(module, "cur_task", None)
            # if "lora_tasks_A" in sub_sens:
            #     for t, val in sub_sens["lora_tasks_A"].items():
            #         if val is None:
            #             continue
            #         if t == cur_task:
            #             importance += alpha_cur * val
            #         else:
            #             importance += alpha_others * val
            # # 這樣就確保 shared_lora > cur_task > 其他任務

            # === [3] 計算 importance（shared + task-specific）===
            if sub_sens["lora_A"] is not None:
                importance = alpha_shared * sub_sens["lora_A"].clone()
            else:
                importance = torch.zeros_like(c_mask)

            if "lora_tasks_A" in sub_sens:
                for t, val in sub_sens["lora_tasks_A"].items():
                    if val is None:
                        continue
                    alpha_t = alpha_task_specific.get(t, 1.0)
                    importance += alpha_t * val

            # 最後乘上 c_mask，避免已經被 prune 的維度再度參與
            importance *= c_mask

            # ---- 3) 排序拿最小的 need_prune_num 個維度把 mask 設為 0 ----
            can_prune = torch.argsort(importance)[:need_prune_num]
            mask[can_prune] = 0

            # 如果是 attn，要 reshape 回去
            if is_attn:
                # mask => shape = [#heads], 需還原
                new_mask = mask.new_ones(module.lora_mask.shape)
                # new_mask shape = [total_heads, head_dim]
                new_mask = new_mask.reshape(-1, head_dim)
                # broadcast mask.unsqueeze(1) => shape [#heads, 1]
                new_mask = new_mask * mask.unsqueeze(1)
                new_mask = new_mask.reshape(-1)
                module.lora_mask.data = new_mask
            else:
                module.lora_mask.data = mask

        else:
            # 如果不是 _is_target_larer(mod)，檢查是否有 base weight
            if hasattr(module, 'weight'):
                original_param_num += np.prod(module.weight.shape)

    # print("pruned/original parameters number:{:3f}/{:3f}  ratio:{:3f}".format(
    #     pruned_param_num*1e-9,
    #     original_param_num*1e-9,
    #     pruned_param_num/original_param_num
    # ))

    return pruned_param_num, original_param_num

def init_sensitivity_dict_vit_multi_task_clean(model):
    """
    為多任務 ViT 模型初始化敏感度 (sensitivity) 字典。
    將所有張量建立在 CPU 上，以避免佔用 GPU memory。
    """
    sensitivity_record = {}
    for full_name, module in model.named_modules():
        if _is_target_larer(module):
            module_name = full_name.split('.')[-1]
            
            if module_name in pruning_groups_vit['self_attn']:
                head_dim = module.out_features // NUM_ATTENTION_HEADS
                groups = module.out_features // head_dim
            else:
                groups = module.out_features
            
            name = convert_name_vit(full_name)
            
            if name in sensitivity_record:
                continue
                
            has_shared_A = hasattr(module, "lora_A") and (module.lora_A is not None)
            has_tasks_A = hasattr(module, "lora_tasks_A") and (module.lora_tasks_A is not None)

            if not has_shared_A and not has_tasks_A:
                continue

            sensitivity_record[name] = {}

            # 1) 共享 lora_A
            if has_shared_A:
                # ✅ 建在 CPU 上
                sensitivity_record[name]["lora_A"] = module.lora_A.weight.data.new_zeros(groups).cpu()
            else:
                sensitivity_record[name]["lora_A"] = None

            # 2) 多任務 A
            sensitivity_record[name]["lora_tasks_A"] = {}
            if has_tasks_A:
                for t in module.lora_tasks_A:
                    sensitivity_record[name]["lora_tasks_A"][t] = module.lora_tasks_A[t].weight.data.new_zeros(groups).cpu()

    return sensitivity_record

def update_sensitivity_dict_vit_multi_task_clean(model, s_dict, pruning_type):
    """
    多任務 VIT 的敏感度更新函式。針對每個 LoRA 層計算 shared & task-specific 的敏感度，
    結果存回 CPU 上的 s_dict，節省 GPU memory。
    """

    USE_CHANNELWISE_NORM = True
    USE_SOFTMAX_FOR_NORM = False

    # ✅ 初始化 sensitivity 字典（全部在 CPU）
    s_all = init_sensitivity_dict_vit_multi_task_clean(model)

    for full_name, module in model.named_modules():
        if _is_target_larer(module):
            is_attn = any(k in full_name for k in pruning_groups_vit['self_attn'])
            fan_in = any(k in full_name for k in pruning_groups_vit['ffn_wo'])

            sub_sens = compute_sensitivity_multi_task_clean(module, is_attn, pruning_type, fan_in)

            name = convert_name_vit(full_name)

            # ✅ Channel-wise norm scaling
            if USE_CHANNELWISE_NORM:
                norm_scores = {}

                # shared
                if hasattr(module, "lora_A") and hasattr(module, "lora_B") and sub_sens["lora_A"] is not None:
                    try:
                        norm_scores["shared"] = (
                            torch.norm(module.lora_A.weight, p='fro').detach().cpu() *
                            torch.norm(module.lora_B.weight, p='fro').detach().cpu()
                        )
                    except Exception as e:
                        print(f"[WARN] Skip norm scaling shared_lora: {e}")

                # task-specific
                if hasattr(module, "lora_tasks_A") and hasattr(module, "lora_tasks_B") and "lora_tasks_A" in sub_sens:
                    for task in sub_sens["lora_tasks_A"]:
                        if sub_sens["lora_tasks_A"][task] is None:
                            continue
                        try:
                            A = module.lora_tasks_A[task]
                            B = module.lora_tasks_B[task]
                            norm_scores[task] = (
                                torch.norm(A.weight, p='fro').detach().cpu() *
                                torch.norm(B.weight, p='fro').detach().cpu()
                            )
                        except Exception as e:
                            print(f"[WARN] Skip norm scaling task_lora {task}: {e}")

                if len(norm_scores) > 0:
                    keys, values = zip(*norm_scores.items())
                    norm_tensor = torch.stack(values)

                    if USE_SOFTMAX_FOR_NORM:
                        norm_tensor = torch.softmax(norm_tensor, dim=0)

                    norm_dict = {k: v for k, v in zip(keys, norm_tensor)}

                    if "shared" in norm_dict and sub_sens["lora_A"] is not None:
                        sub_sens["lora_A"] = sub_sens["lora_A"] * norm_dict["shared"]

                    for t in sub_sens["lora_tasks_A"]:
                        if sub_sens["lora_tasks_A"][t] is not None and t in norm_dict:
                            sub_sens["lora_tasks_A"][t] = sub_sens["lora_tasks_A"][t] * norm_dict[t]

            # ✅ 強制 sensitivity tensor 搬到 CPU
            if sub_sens["lora_A"] is not None:
                sub_sens["lora_A"] = sub_sens["lora_A"].cpu()
            for t in sub_sens["lora_tasks_A"]:
                if sub_sens["lora_tasks_A"][t] is not None:
                    sub_sens["lora_tasks_A"][t] = sub_sens["lora_tasks_A"][t].cpu()

            if name not in s_all:
                continue

            # ✅ 加總到 s_all（CPU 上）
            if s_all[name]["lora_A"] is not None and sub_sens["lora_A"] is not None:
                s_all[name]["lora_A"] += sub_sens["lora_A"]
            for t, val in sub_sens["lora_tasks_A"].items():
                if t in s_all[name]["lora_tasks_A"]:
                    s_all[name]["lora_tasks_A"][t] += val

    # ✅ NaN check
    for name, sub_dict in s_all.items():
        if sub_dict["lora_A"] is not None and torch.isnan(sub_dict["lora_A"].sum()):
            return s_dict
        for t, val in sub_dict["lora_tasks_A"].items():
            if torch.isnan(val.sum()):
                return s_dict

    # ✅ 0.9 / 0.1 EMA 更新（CPU 上進行）
    for name, sub_dict in s_dict.items():
        if sub_dict["lora_A"] is not None and s_all[name]["lora_A"] is not None:
            sub_dict["lora_A"] = sub_dict["lora_A"].cpu() * 0.9 + s_all[name]["lora_A"] * 0.1
        for t, val in sub_dict["lora_tasks_A"].items():
            sub_dict["lora_tasks_A"][t] = val.cpu() * 0.9 + s_all[name]["lora_tasks_A"][t] * 0.1

    return s_dict

def local_prune_vit_multi_task_clean(model, s_dict, ratio, target_ratio, shared_lora_weights_dict, specific_lora_weights_dict):
    original_param_num = 0
    pruned_param_num = 0

    for full_name, module in model.named_modules():
        if _is_target_larer(module):
            original_param_num += np.prod(module.weight.shape)
            pruned_param_num += np.prod(module.weight.shape) * ratio

            is_attn = any(k in full_name for k in pruning_groups_vit['self_attn'])
            fan_in = any(k in full_name for k in pruning_groups_vit['ffn_wo'])
            if fan_in:
                continue

            name = convert_name_vit(full_name)
            layer_idx = find_layer(full_name)

            if not hasattr(module, 'lora_mask'):
                continue

            # 跳過已經夠 sparse 的 layer
            if (1 - module.lora_mask.mean()).item() >= target_ratio:
                continue

            total_num = module.lora_mask.numel()
            c_mask = module.lora_mask.data.detach().cpu()
            mask = torch.ones_like(c_mask)

            if is_attn:
                head_dim = module.out_features // NUM_ATTENTION_HEADS
                mask = mask.reshape(-1, head_dim)[:, 0]
                c_mask = c_mask.reshape(-1, head_dim)[:, 0]
                total_num /= head_dim

            need_prune_num = int(total_num * ratio)

            if name not in s_dict:
                continue
            sub_sens = s_dict[name]

            alpha_shared = 1.0
            alpha_task_specific = {}

            if layer_idx in shared_lora_weights_dict:
                task_weights = shared_lora_weights_dict[layer_idx]
                alpha_shared = sum(
                    v.mean().item() if isinstance(v, torch.Tensor) else float(v)
                    for v in task_weights.values()
                )

            if layer_idx in specific_lora_weights_dict:
                specific_weights = specific_lora_weights_dict[layer_idx]
                alpha_task_specific = {
                    t: (v.mean().item() if isinstance(v, torch.Tensor) else float(v))
                    for t, v in specific_weights.items()
                }
            else:
                alpha_task_specific = {t: 1.0 for t in sub_sens.get("lora_tasks_A", {})}

            # ✅ importance 計算都在 CPU 上
            importance = torch.zeros_like(sub_sens["lora_A"]) if sub_sens["lora_A"] is not None else torch.zeros_like(c_mask)

            if sub_sens["lora_A"] is not None:
                importance = alpha_shared * sub_sens["lora_A"].clone()

            for t, val in sub_sens["lora_tasks_A"].items():
                if val is None:
                    continue
                alpha_t = alpha_task_specific.get(t, 1.0)
                importance += alpha_t * val

            importance *= c_mask

            # ✅ prune 最低 importance 的 index
            can_prune = torch.argsort(importance)[:need_prune_num]
            mask[can_prune] = 0

            # ✅ 還原 attn 結構（CPU 上操作）
            if is_attn:
                new_mask = mask.new_ones(module.lora_mask.shape)
                new_mask = new_mask.reshape(-1, head_dim)
                new_mask = new_mask * mask.unsqueeze(1)
                new_mask = new_mask.reshape(-1)
                module.lora_mask.data = new_mask.to(module.lora_mask.device)
            else:
                module.lora_mask.data = mask.to(module.lora_mask.device)

        else:
            if hasattr(module, 'weight'):
                original_param_num += np.prod(module.weight.shape)

    return pruned_param_num, original_param_num

def init_sensitivity_dict_vit_multi_task_moe(model):
    """
    為多任務 ViT 模型初始化敏感度 (sensitivity) 字典，適用於 MoE Shared LoRA。
    只要是 MultiTaskLinearS1TE，就會在字典中建立：
      sensitivity_record[name]["lora_A_list"][i]   -> 共享 lora_A_list[i] 的敏感度 (一個 1D 張量)
    """
    sensitivity_record = {}
    for full_name, module in model.named_modules():
        if _is_target_larer(module):
            module_name = full_name.split('.')[-1]
            
            if module_name in pruning_groups_vit['self_attn']:
                head_dim = module.out_features // NUM_ATTENTION_HEADS
                groups = module.out_features // head_dim
            else:
                groups = module.out_features
            
            name = convert_name_vit(full_name)
            
            if name in sensitivity_record:
                continue
                
             # 檢查是否具有 Shared LoRA
            has_shared_lora = hasattr(module, "lora_A_list") and (module.lora_A_list is not None)

            if not has_shared_lora:
                continue

            sensitivity_record[name] = {}

            # ✅ 共享 LoRA (lora_A_list)
            if has_shared_lora:
                sensitivity_record[name]["lora_A_list"] = []
                for i in range(len(module.lora_A_list)):  # 遍歷 `num_shared_lora`
                    sensitivity_record[name]["lora_A_list"].append(
                        module.lora_A_list[i].weight.data.new_zeros(groups)
                    )
            else:
                sensitivity_record[name]["lora_A_list"] = None  # 沒有 LoRA 時設為 None

    return sensitivity_record

def update_sensitivity_dict_vit_multi_task_moe(model, s_dict, pruning_type):
    """
    多任務 ViT 的敏感度更新函式，適用於 MoE Shared LoRA。
    會對每個自訂的 target layer 計算出 Shared LoRA 的敏感度，並加到 s_all。
    最後把 s_all 用 0.9/0.1 的比例合併到 s_dict。
    """

    s_all = init_sensitivity_dict_vit_multi_task_moe(model)

    # 2) 遍歷每個模組
    for full_name, module in model.named_modules():
        if _is_target_larer(module):

            # is_attn = full_name.split('.')[-1] in pruning_groups_t5['self_attn']
            # fan_in = full_name.split('.')[-1] in pruning_groups_t5['ffn_wo']

            is_attn = False
            fan_in = False

            for attn_item in pruning_groups_vit['self_attn']:
                if attn_item in full_name:
                    is_attn = True
            
            for fan_in_item in pruning_groups_vit['ffn_wo']:
                if fan_in_item in full_name:
                    fan_in = True

            sub_sens = compute_sensitivity_multi_task_moe(module, is_attn, pruning_type, fan_in)

            name = convert_name_vit(full_name)

            if name not in s_all:
                continue

            # ✅ **更新 Shared LoRA 的敏感度**
            if "lora_A_list" in s_all[name]:
                for i in range(len(module.lora_A_list)):  # 遍歷 `num_shared_lora`
                    if sub_sens["lora_A_list"][i] is not None:
                        s_all[name]["lora_A_list"][i] += sub_sens["lora_A_list"][i]

    # **檢查是否有 NaN 值，防止錯誤**
    for name, sub_dict in s_all.items():
        if sub_dict["lora_A_list"] is not None:
            for i, val in enumerate(sub_dict["lora_A_list"]):
                if torch.isnan(val.sum()):
                    return s_dict  # 遇到 NaN，則不更新

    # ✅ **用 0.9/0.1 更新 s_dict**
    for name, sub_dict in s_dict.items():
        if "lora_A_list" in sub_dict and "lora_A_list" in s_all[name]:
            for i in range(len(sub_dict["lora_A_list"])):
                sub_dict["lora_A_list"][i] = (
                    sub_dict["lora_A_list"][i] * 0.9 + s_all[name]["lora_A_list"][i] * 0.1
                )

    return s_dict

def local_prune_vit_multi_task_moe(model, s_dict, ratio, target_ratio, alpha_shared_map=None):
    original_param_num = 0
    pruned_param_num = 0

    for full_name, module in model.named_modules():
        if _is_target_larer(module):
            original_param_num += np.prod(module.weight.shape)
            pruned_param_num += np.prod(module.weight.shape) * ratio

            # is_attn = full_name.split('.')[-1] in pruning_groups_t5['self_attn']
            # # 如果是 ff WO 層，可能跳過
            # if full_name.split('.')[-1] in pruning_groups_t5['ffn_wo']:
            #     continue

            is_attn = False
            fan_in = False

            for attn_item in pruning_groups_vit['self_attn']:
                if attn_item in full_name:
                    is_attn = True
            
            for fan_in_item in pruning_groups_vit['ffn_wo']:
                if fan_in_item in full_name:
                    fan_in = True
            
            if fan_in:
                continue

            # 把最後一段名稱拿掉
            # name = ".".join(full_name.split('.')[:-1])

            name = convert_name_vit(full_name)
            layer_idx = find_layer(full_name)

            if not hasattr(module, 'lora_mask'):
                continue

            # 若已有足夠 pruning 比例，就不再 prune
            if (1 - module.lora_mask.mean()).item() >= target_ratio:
                continue

            total_num = module.lora_mask.numel()
            c_mask = module.lora_mask.data
            mask = torch.ones_like(c_mask)

            if is_attn:
                head_dim = module.out_features // NUM_ATTENTION_HEADS
                # 只看第 0 個 head 來算 importance
                mask = mask.reshape(-1, head_dim)[:, 0]
                c_mask = c_mask.reshape(-1, head_dim)[:, 0]
                total_num /= head_dim

            need_prune_num = int(total_num * ratio)

             # ---- 1) 取得該層對應的敏感度 s_dict[name] ----
            if name not in s_dict:
                continue  # 沒有紀錄則跳過
            sub_sens = s_dict[name]

            # ✅ 根據該層名稱抓對應 alpha_shared_list
            num_lora = len(module.lora_A_list) if module.lora_A_list is not None else 0
            alpha_shared_list = []
            if alpha_shared_map is not None and f'layer_{layer_idx}' in alpha_shared_map:
                alpha_shared_list = alpha_shared_map[f'layer_{layer_idx}']
                if isinstance(alpha_shared_list, torch.Tensor):
                    alpha_shared_list = alpha_shared_list.tolist()
            else:
                alpha_shared_list = [1.0] * num_lora  # fallback

            assert len(alpha_shared_list) == num_lora, f"layer_{layer_idx} 的 alpha_shared_list 長度錯誤，應為 {num_lora}"

            # ---- 2) 計算 importance ----
            # ✅ 計算 `num_shared_lora` 個分支的 importance
            importance_list = []
            if "lora_A_list" in sub_sens:
                for i in range(len(module.lora_A_list)):  # 遍歷 `num_shared_lora`
                    if sub_sens["lora_A_list"][i] is None:
                        continue
                    importance_list.append(alpha_shared_list[i] * sub_sens["lora_A_list"][i])

            # ✅ 合併 `importance_list`
            if importance_list:
                importance = sum(importance_list)
            else:
                importance = torch.zeros_like(c_mask)

            # 最後乘上 c_mask，避免已經被 prune 的維度再度參與
            importance *= c_mask

            # ---- 3) 排序拿最小的 need_prune_num 個維度把 mask 設為 0 ----
            can_prune = torch.argsort(importance)[:need_prune_num]
            mask[can_prune] = 0

            # 如果是 attn，要 reshape 回去
            if is_attn:
                # mask => shape = [#heads], 需還原
                new_mask = mask.new_ones(module.lora_mask.shape)
                # new_mask shape = [total_heads, head_dim]
                new_mask = new_mask.reshape(-1, head_dim)
                # broadcast mask.unsqueeze(1) => shape [#heads, 1]
                new_mask = new_mask * mask.unsqueeze(1)
                new_mask = new_mask.reshape(-1)
                module.lora_mask.data = new_mask
            else:
                module.lora_mask.data = mask

        else:
            # 如果不是 _is_target_larer(mod)，檢查是否有 base weight
            if hasattr(module, 'weight'):
                original_param_num += np.prod(module.weight.shape)

    # print("pruned/original parameters number:{:3f}/{:3f}  ratio:{:3f}".format(
    #     pruned_param_num*1e-9,
    #     original_param_num*1e-9,
    #     pruned_param_num/original_param_num
    # ))

    return pruned_param_num, original_param_num

def local_prune_vit_multi_task_baseline(model, ratio, target_ratio):
    original_param_num = 0
    pruned_param_num = 0

    for full_name, module in model.named_modules():
        if _is_target_larer(module):
            original_param_num += np.prod(module.weight.shape)
            pruned_param_num += np.prod(module.weight.shape) * ratio

            is_attn = any(name in full_name for name in pruning_groups_vit['self_attn'])
            fan_in = any(name in full_name for name in pruning_groups_vit['ffn_wo'])
            if fan_in:
                continue

            name = convert_name_vit(full_name)
            if not hasattr(module, 'lora_mask'):
                continue

            if (1 - module.lora_mask.mean()).item() >= target_ratio:
                continue

            total_num = module.lora_mask.numel()
            c_mask = module.lora_mask.data
            mask = torch.ones_like(c_mask)

            if is_attn:
                head_dim = module.out_features // NUM_ATTENTION_HEADS
                mask = mask.reshape(-1, head_dim)[:, 0]
                c_mask = c_mask.reshape(-1, head_dim)[:, 0]
                total_num /= head_dim

            need_prune_num = int(total_num * ratio)

            # === 這裡只用 Linear 本身的 weight 來做 pruning ===
            with torch.no_grad():
                weight = module.weight.data  # 原始 Linear weight
                importance = torch.norm(weight, p=2, dim=1)
                if is_attn:
                    importance = importance.reshape(-1, head_dim)[:, 0]
                importance *= c_mask  # 避免重新剪到已經剪掉的

            can_prune = torch.argsort(importance)[:need_prune_num]
            mask[can_prune] = 0

            if is_attn:
                new_mask = mask.new_ones(module.lora_mask.shape)
                new_mask = new_mask.reshape(-1, head_dim)
                new_mask = new_mask * mask.unsqueeze(1)
                new_mask = new_mask.reshape(-1)
                module.lora_mask.data = new_mask
            else:
                module.lora_mask.data = mask

        elif hasattr(module, 'weight'):
            original_param_num += np.prod(module.weight.shape)

    return pruned_param_num, original_param_num

# (前置步驟：與上次建議相同，需要先執行 loss.backward() 來獲得梯度)

# 假設 NUM_ATTENTION_HEADS, _is_target_larer, convert_name_vit, pruning_groups_vit 已定義

def local_prune_vit_multi_task_ovit(model, ratio, target_ratio):
    """
    使用近似 oViT/OBS 的二階方法對 ViT 模型進行結構化剪枝。

    Args:
        model (torch.nn.Module): 要剪枝的模型。
        ratio (float): 本次迭代要剪枝的比例。
        target_ratio (float): 總體目標剪枝率。

    Returns:
        tuple: (本次剪枝的參數數量, 原始總參數數量)
    """
    original_param_num = 0
    pruned_param_num = 0

    for full_name, module in model.named_modules():
        # 判斷是否為要剪枝的目標層 (例如 nn.Linear)
        if _is_target_larer(module):
            
            original_param_num += np.prod(module.weight.shape)
            pruned_param_num += np.prod(module.weight.shape) * ratio
            
            # 判斷是否為 Attention 層或 FFN 層
            is_attn = any(name in full_name for name in pruning_groups_vit['self_attn'])
            fan_in = any(name in full_name for name in pruning_groups_vit['ffn_wo'])
            if fan_in:
                continue

            name = convert_name_vit(full_name)
            if not hasattr(module, 'lora_mask'):
                continue

            # 如果當前層的剪枝率已達到目標，則跳過
            if (1 - module.lora_mask.mean()).item() >= target_ratio:
                continue

            total_num = module.lora_mask.numel()
            c_mask = module.lora_mask.data
            mask = torch.ones_like(c_mask)

            if is_attn:
                head_dim = module.out_features // NUM_ATTENTION_HEADS
                mask = mask.reshape(-1, head_dim)[:, 0]
                c_mask = c_mask.reshape(-1, head_dim)[:, 0]
                total_num /= head_dim

            need_prune_num = int(total_num * ratio)

            # === 修改重點：使用二階顯著性分數 (近似 oViT / OBS) ===
            with torch.no_grad():
                if module.weight.grad is None:
                    print(f"Warning: Gradient for {full_name} is None. Skipping.")
                    continue

                # oViT/OBS 的核心是移除顯著性最低的權重。
                # 顯著性分數 Saliency = 0.5 * (weight)^2 * H_ii
                # 其中 Hessian 對角線 H_ii 可以用 (gradient)^2 來近似。
                # 因此，我們計算每個權重的 (weight)^2 * (gradient)^2 作為顯著性。
                saliency = (module.weight.data.clone() ** 2) * (module.weight.grad ** 2)

                # 沿著維度 1 加總，得到每個輸出神經元或每個頭的聚合顯著性
                importance = torch.sum(saliency, dim=1)

                if is_attn:
                    # 如果是 attention layer，將 importance reshape 後加總，得到每個 head 的重要性
                    head_dim = module.out_features // NUM_ATTENTION_HEADS
                    importance = importance.reshape(-1, head_dim).sum(dim=1)
                
                # 將已經被剪掉的部分的重要性設為一個極大值，確保不會再被選中
                # (1 - c_mask) 代表已剪枝的部分
                importance += torch.max(importance) * (1 - c_mask)

            # 找到重要性(顯著性)最低的 can_prune 個索引
            # 這些是我們想要剪掉的結構
            can_prune = torch.argsort(importance)[:need_prune_num]
            mask[can_prune] = 0

            # --- 後面的程式碼維持不變，負責將 mask 應用回去 ---
            if is_attn:
                new_mask = mask.new_ones(module.lora_mask.shape)
                new_mask = new_mask.reshape(-1, head_dim)
                new_mask = new_mask * mask.unsqueeze(1)
                new_mask = new_mask.reshape(-1)
                module.lora_mask.data = new_mask
            else:
                module.lora_mask.data = mask

        elif hasattr(module, 'weight'):
            original_param_num += np.prod(module.weight.shape)

    return pruned_param_num, original_param_num

def local_prune_swin_multi_task_ovit(model, ratio, target_ratio):
    """
    使用近似 oViT/OBS 的二階方法對 Swin Transformer 模型進行結構化剪枝。
    此函數將原有的 L2-norm (magnitude-based) 方法替換為二階顯著性分數。

    Args:
        model (torch.nn.Module): 要剪枝的 Swin Transformer 模型。
        ratio (float): 本次迭代要剪枝的比例。
        target_ratio (float): 總體目標剪枝率。

    Returns:
        tuple: (本次剪枝的參數數量, 原始總參數數量)
    """
    original_param_num = 0
    pruned_param_num = 0

    for full_name, module in model.named_modules():
        if _is_target_larer(module):
            original_param_num += np.prod(module.weight.shape)
            pruned_param_num += np.prod(module.weight.shape) * ratio

            is_attn = any(name in full_name for name in pruning_groups_vit['self_attn'])
            fan_in = any(name in full_name for name in pruning_groups_vit['ffn_wo'])
            if fan_in:
                continue

            name = convert_name_swin(full_name)
            if not hasattr(module, 'lora_mask'):
                continue

            if (1 - module.lora_mask.mean()).item() >= target_ratio:
                continue

            total_num = module.lora_mask.numel()
            c_mask = module.lora_mask.data
            mask = torch.ones_like(c_mask)

            if is_attn:
                head_dim = module.out_features // NUM_ATTENTION_HEADS
                mask = mask.reshape(-1, head_dim)[:, 0]
                c_mask = c_mask.reshape(-1, head_dim)[:, 0]
                total_num /= head_dim

            need_prune_num = int(total_num * ratio)

            # === 修改重點：使用二階顯著性分數 (近似 oViT / OBS) ===
            with torch.no_grad():
                if module.weight.grad is None:
                    print(f"Warning: Gradient for {full_name} is None. Skipping.")
                    continue
                
                # 計算二階顯著性分數
                saliency = (module.weight.data.clone() ** 2) * (module.weight.grad ** 2)
                importance = torch.sum(saliency, dim=1)

                if is_attn:
                    # 如果是 attention layer，將 importance reshape 後加總，得到每個 head 的重要性
                    head_dim = module.out_features // NUM_ATTENTION_HEADS
                    importance = importance.reshape(-1, head_dim).sum(dim=1)

                # 將已經被剪掉的部分的重要性設為一個極大值
                importance += torch.max(importance) * (1 - c_mask)

            # 找到重要性最低的 can_prune 個索引
            can_prune = torch.argsort(importance)[:need_prune_num]
            mask[can_prune] = 0

            # --- 後面的程式碼維持不變，負責將 mask 應用回去 ---
            if is_attn:
                new_mask = mask.new_ones(module.lora_mask.shape)
                new_mask = new_mask.reshape(-1, head_dim)
                new_mask = new_mask * mask.unsqueeze(1)
                new_mask = new_mask.reshape(-1)
                module.lora_mask.data = new_mask
            else:
                module.lora_mask.data = mask

        elif hasattr(module, 'weight'):
            original_param_num += np.prod(module.weight.shape)

    return pruned_param_num, original_param_num

def local_prune_swin_multi_task_baseline(model, ratio, target_ratio):
    original_param_num = 0
    pruned_param_num = 0

    for full_name, module in model.named_modules():
        if _is_target_larer(module):
            original_param_num += np.prod(module.weight.shape)
            pruned_param_num += np.prod(module.weight.shape) * ratio

            is_attn = any(name in full_name for name in pruning_groups_vit['self_attn'])
            fan_in = any(name in full_name for name in pruning_groups_vit['ffn_wo'])
            if fan_in:
                continue

            name = convert_name_swin(full_name)
            if not hasattr(module, 'lora_mask'):
                continue

            if (1 - module.lora_mask.mean()).item() >= target_ratio:
                continue

            total_num = module.lora_mask.numel()
            c_mask = module.lora_mask.data
            mask = torch.ones_like(c_mask)

            # 判斷 attention 是否需要 head-wise pruning
            if is_attn:
                head_dim = module.out_features // NUM_ATTENTION_HEADS
                mask = mask.reshape(-1, head_dim)[:, 0]
                c_mask = c_mask.reshape(-1, head_dim)[:, 0]
                total_num /= head_dim

            need_prune_num = int(total_num * ratio)

            with torch.no_grad():
                weight = module.weight.data
                importance = torch.norm(weight, p=2, dim=1)
                if is_attn:
                    importance = importance.reshape(-1, head_dim)[:, 0]
                importance *= c_mask

            can_prune = torch.argsort(importance)[:need_prune_num]
            mask[can_prune] = 0

            if is_attn:
                new_mask = mask.new_ones(module.lora_mask.shape)
                new_mask = new_mask.reshape(-1, head_dim)
                new_mask = new_mask * mask.unsqueeze(1)
                new_mask = new_mask.reshape(-1)
                module.lora_mask.data = new_mask
            else:
                module.lora_mask.data = mask

        elif hasattr(module, 'weight'):
            original_param_num += np.prod(module.weight.shape)

    return pruned_param_num, original_param_num

def local_prune_vit_multi_task_with_gradient_memory(model, ratio, target_ratio):
    original_param_num = 0
    pruned_param_num = 0

    for full_name, module in model.named_modules():
        if _is_target_larer(module):
            assert module.weight.grad is not None, f"Gradients not found for {full_name}. Make sure .backward(retain_graph=True) was called."

            original_param_num += np.prod(module.weight.shape)
            pruned_param_num += np.prod(module.weight.shape) * ratio

            is_attn = any(name in full_name for name in pruning_groups_vit['self_attn'])
            fan_in = any(name in full_name for name in pruning_groups_vit['ffn_wo'])
            if fan_in or not hasattr(module, 'lora_mask'):
                continue
            if (1 - module.lora_mask.mean()).item() >= target_ratio:
                continue

            total_num = module.lora_mask.numel()
            c_mask = module.lora_mask  # 不用 .data
            mask = torch.ones_like(c_mask)

            if is_attn:
                head_dim = module.out_features // NUM_ATTENTION_HEADS
                c_mask = c_mask.reshape(-1, head_dim)[:, 0]
                mask = mask.reshape(-1, head_dim)[:, 0]
                total_num /= head_dim

            need_prune_num = int(total_num * ratio)

            # === GPU 記憶體肥化版剪枝準則 ===
            weight = module.weight
            grad = module.weight.grad

            # 故意保留 graph、不用 detach，也加入中間張量
            tmp = weight * grad
            tmp2 = tmp.pow(2) + torch.randn_like(tmp) * 1e-6  # 額外暫存張量
            importance = tmp2.sum(dim=1).sqrt()

            if is_attn:
                importance = importance.reshape(-1, head_dim)[:, 0]
            importance = importance * c_mask  # 不 detach，也不 copy

            mask = mask.clone()
            can_prune = torch.argsort(importance)[:need_prune_num]
            mask[can_prune] = 0

            # === 記憶體更肥：不用 no_grad，保留 computation graph ===
            with torch.no_grad():
                if is_attn:
                    new_mask = torch.ones_like(module.lora_mask)
                    new_mask = new_mask.reshape(-1, head_dim)
                    new_mask = new_mask * mask.unsqueeze(1)
                    new_mask = new_mask.reshape(-1)
                    module.lora_mask.copy_(new_mask)
                else:
                    module.lora_mask.copy_(mask)

        elif hasattr(module, 'weight'):
            original_param_num += np.prod(module.weight.shape)

    model.zero_grad()
    return pruned_param_num, original_param_num

def compute_hessian_diag(loss, weight):
    grads = grad(loss, weight, create_graph=True)[0]
    hessian_diag = []

    for i in range(grads.numel()):
        grad2 = grad(grads.reshape(-1)[i], weight, retain_graph=True)[0]
        hessian_diag.append(grad2.reshape(-1)[i])

    return torch.stack(hessian_diag).detach()

def local_prune_vit_multi_task_with_hessian(model, ratio, target_ratio, loss):
    # torch.autograd.set_detect_anomaly(True)  # ← debug 用，可打開

    original_param_num = 0
    pruned_param_num = 0

    for full_name, module in model.named_modules():
        if _is_target_larer(module):
            assert module.weight.grad is not None, f"Gradients not found for {full_name}. Make sure .backward(retain_graph=True) was called."

            original_param_num += np.prod(module.weight.shape)
            pruned_param_num += np.prod(module.weight.shape) * ratio

            is_attn = any(name in full_name for name in pruning_groups_vit['self_attn'])
            fan_in = any(name in full_name for name in pruning_groups_vit['ffn_wo'])
            if fan_in or not hasattr(module, 'lora_mask'):
                continue

            if (1 - module.lora_mask.mean()).item() >= target_ratio:
                continue

            total_num = module.lora_mask.numel()
            c_mask = module.lora_mask.detach()
            mask = torch.ones_like(c_mask)

            if is_attn:
                head_dim = module.out_features // NUM_ATTENTION_HEADS
                c_mask = c_mask.reshape(-1, head_dim)[:, 0]
                mask = mask.reshape(-1, head_dim)[:, 0]
                total_num /= head_dim

            need_prune_num = int(total_num * ratio)

            weight = module.weight
            hessian_diag = compute_hessian_diag(loss, weight)
            importance = (weight.detach().reshape(-1) ** 2) * hessian_diag
            importance = importance.view(weight.shape[0], -1).sum(dim=1)

            if is_attn:
                importance = importance.reshape(-1, head_dim)[:, 0]
            importance *= c_mask

            mask = mask.clone()  # avoid in-place
            can_prune = torch.argsort(importance)[:need_prune_num]
            mask[can_prune] = 0

            with torch.no_grad():
                if is_attn:
                    new_mask = torch.ones_like(module.lora_mask)
                    new_mask = new_mask.reshape(-1, head_dim)
                    new_mask = new_mask * mask.unsqueeze(1)
                    new_mask = new_mask.reshape(-1)
                    module.lora_mask.copy_(new_mask)
                else:
                    module.lora_mask.copy_(mask)

        elif hasattr(module, 'weight'):
            original_param_num += np.prod(module.weight.shape)

    model.zero_grad()
    return pruned_param_num, original_param_num


