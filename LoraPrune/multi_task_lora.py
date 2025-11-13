# coding=utf-8
# Copyright 2023-present the HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import importlib
import math
import re
import warnings
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import List, Literal, Optional, Union, Dict, Callable
import numpy as np
import random
import torch.backends.cudnn as cudnn
from torch.utils.checkpoint import checkpoint

import peft
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.pytorch_utils import Conv1D
from peft import LoftQConfig, LoraRuntimeConfig
from functools import partial

from peft.utils import PeftType, transpose
from peft import PeftConfig

from collections import defaultdict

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

def is_bnb_available():
    return importlib.util.find_spec("bitsandbytes") is not None

if is_bnb_available():
    import bitsandbytes as bnb
    from bitsandbytes.nn.modules import Int8Params

def find_layer_vit(name, pattern="encoder.layer"):
    match = re.search(rf"{pattern}\.(\d+)", name)  # 找出層的索引
    layer_idx = -1
    if match:
        layer_idx = int(match.group(1))
    return layer_idx

def find_layer_swin(name, pattern=r"encoder\.layers\.(\d+)\.blocks\.(\d+)"):
    match = re.search(pattern, name)
    if match:
        stage = int(match.group(1))
        block = int(match.group(2))
        return f"{stage}_{block}"  # 回傳唯一 key，可對應 gate_networks["layer_1_5"]
    return None

@dataclass
class LoraConfig(PeftConfig):
    """
    This is the configuration class to store the configuration of a [`~peft.Lora`].

    Args:
        r (`int`): Lora attention dimension
        target_modules (`Union[List[str],str]`): The names of the modules to apply Lora to.
        lora_alpha (`float`): The alpha parameter for Lora scaling.
        lora_dropout (`float`): The dropout probability for Lora layers.
        merge_weights (`bool`):
            Whether to merge the weights of the Lora layers with the base transformer model in `eval` mode.
        fan_in_fan_out (`bool`): Set this to True if the layer to replace stores weight like (fan_in, fan_out)
        enable_lora ( `List[bool]`): Used with `lora.MergedLinear`.
        bias (`str`): Bias type for Lora. Can be 'none', 'all' or 'lora_only'
        modules_to_save (`List[str]`):List of modules apart from LoRA layers to be set as trainable
            and saved in the final checkpoint.
    """

    r: int = field(default=8, metadata={"help": "Lora attention dimension"})
    target_modules: Optional[Union[List[str], str]] = field(
        default=None,
        metadata={
            "help": "List of module names or regex expression of the module names to replace with Lora."
            "For example, ['q', 'v'] or '.*decoder.*(SelfAttention|EncDecAttention).*(q|v)$' "
        },
    )
    lora_alpha: int = field(default=None, metadata={"help": "Lora alpha"})
    lora_dropout: float = field(default=None, metadata={"help": "Lora dropout"})
    merge_weights: bool = field(
        default=False, metadata={"help": "Merge weights of the original model and the Lora model"}
    )
    fan_in_fan_out: bool = field(
        default=False,
        metadata={"help": "Set this to True if the layer to replace stores weight like (fan_in, fan_out)"},
    )
    enable_lora: Optional[List[bool]] = field(default=None, metadata={"help": "Used with `lora.MergedLinear`."})
    bias: str = field(default="none", metadata={"help": "Bias type for Lora. Can be 'none', 'all' or 'lora_only'"})
    modules_to_save: Optional[List[str]] = field(
        default=None,
        metadata={
            "help": "List of modules apart from LoRA layers to be set as trainable and saved in the final checkpoint. "
            "For example, in Sequence Classification or Token Classification tasks, "
            "the final layer `classifier/score` are randomly initialized and as such need to be trainable and saved."
        },
    )
    use_rslora: bool = field(
        default=False,
        metadata={
            "help": (
                "When set to True, uses <a href='https://doi.org/10.48550/arXiv.2312.03732'>Rank-Stabilized LoRA</a>"
                " which sets the adapter scaling factor to `lora_alpha/math.sqrt(r)`, since it"
                " was proven to work better. Otherwise, it will use the original default"
                " value of `lora_alpha/r`."
            )
        },
    )
    init_lora_weights: Union[bool, Literal["gaussian", "olora", "pissa", "pissa_niter_[number of iters]", "loftq"]] = field(
        default=True,
        metadata={
            "help": (
                "How to initialize the weights of the LoRA layers. Passing `'True'` (default) results in the default "
                "initialization from the reference implementation from Microsoft. Passing `'gaussian'` results "
                "in Gaussian initialization scaled by the LoRA rank for linear and layers. Setting the initialization "
                "to `'False'` leads to completely random initialization and *is discouraged.*"
                "Passing `'olora'` results in OLoRA initialization."
                "Passing `'pissa'` results in PiSSA initialization."
                "Passing `'pissa_niter_[number of iters]'` initiates Fast-SVD-based PiSSA initialization, "
                "where [number of iters] indicates the number of subspace iterations to perform fsvd, and must be a nonnegative integer."
                "Pass `'loftq'` to use LoftQ initialization"
            ),
        },
    )
    layers_to_transform: Optional[Union[list[int], int]] = field(
        default=None,
        metadata={
            "help": "The layer indexes to transform, is this argument is specified, PEFT will transform only the layers indexes that are specified inside this list. If a single integer is passed, PEFT will transform only the layer at this index. "
            "This only works when target_modules is a list of str."
        },
    )
    layer_replication: Optional[list[tuple[int, int]]] = field(
        default=None,
        metadata={
            "help": (
                "This enables using LoRA to effectively expand a transformer model to a larger size by repeating some layers. "
                "The transformation handles models (currently Llama, Bert or Falcon compatible architectures) with "
                "a module list in the model which it modifies to expand the number of modules. "
                "Base weights are shared so the memory usage is close to the original model. The intended use is these base weights "
                "remain fixed during finetuning but each layer has a separate LoRA adapter so the layers can be specialed via "
                "the adapter layers fit during fine tuning."
                "The format is a list of [start, end) pairs which specify the layer ranges to stack. For example:\n"
                "   Original model has 5 layers labelled by their position in the model: `[0, 1, 2, 3, 4]`\n"
                "   layer_replication: `[[0, 4], [2, 5]]`\n"
                "   Final model will have this arrangement of original layers: `[0, 1, 2, 3, 2, 3, 4]`\n"
                "This format is based on what is used for pass-through merges in mergekit. It makes it simple to select sequential "
                "ranges of a model and stack them while reusing layers at either end of each sequence."
            )
        },
    )
    rank_pattern: Optional[dict] = field(
        default_factory=dict,
        metadata={
            "help": (
                "The mapping from layer names or regexp expression to ranks which are different from the default rank specified by `r`. "
                "For example, `{model.decoder.layers.0.encoder_attn.k_proj: 8`}"
            )
        },
    )
    alpha_pattern: Optional[dict] = field(
        default_factory=dict,
        metadata={
            "help": (
                "The mapping from layer names or regexp expression to alphas which are different from the default alpha specified by `lora_alpha`. "
                "For example, `{model.decoder.layers.0.encoder_attn.k_proj: 32`}"
            )
        },
    )
    megatron_config: Optional[dict] = field(
        default=None,
        metadata={
            "help": (
                "The TransformerConfig from Megatron. It is used to create LoRA's parallel linear layer."
                "You can get it like this, `core_transformer_config_from_args(get_args())`, "
                "these two functions being from Megatron."
                "You need to specify this parameter when you want to apply LoRA to the ColumnParallelLinear and "
                "RowParallelLinear layers of megatron."
                "It should be noted that we may not be able to use the `save_pretrained` and `from_pretrained` "
                "functions, because TransformerConfig may not necessarily be serialized."
                "But when using megatron, we can use `get_peft_model_state_dict` function and "
                "megatron's framework, they can also save and load models and configurations."
            )
        },
    )
    megatron_core: Optional[str] = field(
        default="megatron.core",
        metadata={
            "help": (
                "The core module from Megatron, it is used to create LoRA's parallel linear layer. "
                "It only needs to be passed in when you need to use your own modified megatron core module. "
                "Otherwise, it will use the default value `megatron.core`. "
            )
        },
    )
    # dict type is used when loading config.json
    loftq_config: Union[LoftQConfig, dict] = field(
        default_factory=dict,
        metadata={
            "help": (
                "The configuration of LoftQ. If this is passed, then LoftQ will be used to quantize the backbone "
                "weights and initialize Lora layers. Also set `init_lora_weights='loftq'` in this case."
            )
        },
    )
    use_dora: bool = field(
        default=False,
        metadata={
            "help": (
                "Enable <a href='https://arxiv.org/abs/2402.09353'>'Weight-Decomposed Low-Rank Adaptation' (DoRA)</a>. This technique decomposes the updates of the "
                "weights into two parts, magnitude and direction. Direction is handled by normal LoRA, whereas the "
                "magnitude is handled by a separate learnable parameter. This can improve the performance of LoRA, "
                "especially at low ranks. Right now, DoRA only supports linear and Conv2D layers. DoRA introduces a bigger"
                "overhead than pure LoRA, so it is recommended to merge weights for inference."
            )
        },
    )
    runtime_config: LoraRuntimeConfig = field(
        default_factory=LoraRuntimeConfig, metadata={"help": "Runtime configurations"}
    )

    def keys(self):
        """Returns the keys of the config attributes."""
        return self.__dict__.keys()

    def __post_init__(self):
        self.peft_type = PeftType.LORA
        self.target_modules = (
            set(self.target_modules) if isinstance(self.target_modules, list) else self.target_modules
        )
        # if target_modules is a regex expression, then layers_to_transform should be None
        if isinstance(self.target_modules, str) and self.layers_to_transform is not None:
            raise ValueError("`layers_to_transform` cannot be used when `target_modules` is a str.")

        # if target_modules is a regex expression, then layers_pattern should be None
        if isinstance(self.target_modules, str) and self.layers_pattern is not None:
            raise ValueError("`layers_pattern` cannot be used when `target_modules` is a str.")

        if self.use_dora and self.megatron_config:
            raise ValueError("DoRA does not support megatron_core, please set `use_dora=False`.")

        # handle init_lora_weights and loftq_config
        if self.init_lora_weights == "loftq":
            import importlib

            if not importlib.util.find_spec("scipy"):
                raise ImportError("The required package 'scipy' is not installed. Please install it to continue.")
            if self.loftq_config is None:
                raise ValueError("`loftq_config` must be specified when `init_lora_weights` is 'loftq'.")

        # Using post training conversion of modified base weights to restore their initial values (PiSSA, OLoRA) cannot
        # be correctly done when using rslora + rank_pattern/alpha_pattern. We can't really know if the user intends
        # this when they'll eventually call save_pretrained (i.e. if they'll pass
        # path_initial_model_for_weight_conversionl). Therefore, we only warn but don't raise an error here.
        if (
            self.use_rslora
            and (self.rank_pattern or self.alpha_pattern)
            and (
                (isinstance(self.init_lora_weights, str) and (self.init_lora_weights.startswith("pissa")))
                or (self.init_lora_weights == "olora")
            )
        ):
            msg = (
                "Using Rank-Stabilized LoRA with rank_pattern/alpha_pattern and post-training conversion of modified "
                "base weights (PiSSA, OLoRA) means that you won't be able to pass "
                "`path_initial_model_for_weight_conversion` to `save_pretrained` to restore the initial values of the "
                "base weights; if you intend to do this, please ensure not to use rslora or rank_pattern/alpha_pattern."
            )
            warnings.warn(msg)

        # convert loftq_config to dict
        if self.loftq_config and not isinstance(self.loftq_config, dict):
            self.loftq_config = vars(self.loftq_config)

        self._custom_modules: Optional[dict[type[nn.Mmodule], type[nn.Module]]] = None

    def to_dict(self):
        """
        Returns the configuration for your adapter model as a dictionary. Removes runtime configurations.
        """
        rv = super().to_dict()
        rv.pop("runtime_config")
        return rv
    
    def __getitem__(self, key):
        return self

@dataclass
class MultiTaskLoraConfig(LoraConfig):
    """
    在原本的 LoraConfig 基礎上，額外加入多任務/共享等參數的示例。
    """

    lora_bias: str = "none"

    tasks: Optional[List[str]] = field(
        default=None,
        metadata={"help": "多任務列表，若是 None 代表只有共享 LoRA，不做任務區分"}
    )
    # 你也可以設定：每個任務對應的 rank
    task_r_dict: Optional[dict] = field(
        default_factory=dict,
        metadata={"help": "設定各任務的 rank，若沒有則使用預設的 r"}
    )
    # 共享增量 or 不同 merge 策略
    shared_mode: str = field(
        default="matrix",
        metadata={"help": "可選 'matrix', 'matrixv2', 'addition', 'lora_only' 等等"}
    )
    # 這裡只是示範
    trainable_scale_shared: bool = field(default=False)
    trainable_scale_per_task: bool = field(default=False)
    # 如果要對 pruning mask 做多任務，也可以設定
    use_task_mask: bool = field(
        default=False,
        metadata={"help": "是否讓不同任務使用不同的 mask/prune？"}
    )
    use_shared_mask: bool = field(
        default=False,
        metadata={"help": "是否讓 shared lora 使用不同的 mask/prune？"}
    )

    def __post_init__(self):
        super().__post_init__()  # 先執行父類別的檢查
        if self.tasks is not None:
            # 如果 tasks 不空，就做一些相容性處理
            # 例如：把 target_modules 改成 regex、或檢查 rank/alpha 的 dict
            pass

class LoraModel_prev(torch.nn.Module):
    """
    Creates Low Rank Adapter (Lora) model from a pretrained transformers model.

    Args:
        model ([`transformers.PreTrainedModel`]): The model to be adapted.
        config ([`LoraConfig`]): The configuration of the Lora model.

    Returns:
        `torch.nn.Module`: The Lora model.

    Example::

        >>> from transformers import AutoModelForSeq2SeqLM, LoraConfig >>> from peft import LoraModel, LoraConfig >>>
        config = LoraConfig(
            peft_type="LORA", task_type="SEQ_2_SEQ_LM", r=8, lora_alpha=32, target_modules=["q", "v"],
            lora_dropout=0.01, )
        >>> model = AutoModelForSeq2SeqLM.from_pretrained("t5-base") >>> lora_model = LoraModel(config, model)

    **Attributes**:
        - **model** ([`transformers.PreTrainedModel`]) -- The model to be adapted.
        - **peft_config** ([`LoraConfig`]): The configuration of the Lora model.
    """

    def __init__(self, config, model):
        super().__init__()
        self.peft_config = config
        self.model = model
        self._find_and_replace()
        mark_only_lora_as_trainable(self.model, self.peft_config.bias)
        self.forward = self.model.forward

    def _find_and_replace(self):
        loaded_in_8bit = getattr(self.model, "is_loaded_in_8bit", False)
        if loaded_in_8bit and not is_bnb_available():
            raise ImportError(
                "To use Lora with 8-bit quantization, please install the `bitsandbytes` package. "
                "You can install it with `pip install bitsandbytes`."
            )
        is_target_modules_in_base_model = False
        kwargs = {
            "r": self.peft_config.r,
            "lora_alpha": self.peft_config.lora_alpha,
            "lora_dropout": self.peft_config.lora_dropout,
            "fan_in_fan_out": self.peft_config.fan_in_fan_out,
            "merge_weights": self.peft_config.merge_weights or self.peft_config.inference_mode,
        }
        key_list = [key for key, _ in self.model.named_modules()]
        for key in key_list:
            if isinstance(self.peft_config.target_modules, str):
                target_module_found = re.fullmatch(self.peft_config.target_modules, key)
            else:
                #target_module_found = any(key.endswith(target_key) for target_key in self.peft_config.target_modules)
                target_module_found = any(key.endswith("." + target_key) for target_key in self.peft_config.target_modules)
            if target_module_found:
                if not is_target_modules_in_base_model:
                    is_target_modules_in_base_model = True
                parent, target, target_name = self._get_submodules(key)
                bias = target.bias is not None
                if loaded_in_8bit and isinstance(target, bnb.nn.Linear8bitLt):
                    kwargs.update(
                        {
                            "has_fp16_weights": target.state.has_fp16_weights,
                            "memory_efficient_backward": target.state.memory_efficient_backward,
                            "threshold": target.state.threshold,
                            "index": target.index,
                        }
                    )
                    if self.peft_config.enable_lora is None:
                        new_module = Linear8bitLt(target.in_features, target.out_features, bias=bias, **kwargs)
                    else:
                        kwargs.update({"enable_lora": self.peft_config.enable_lora})
                        new_module = MergedLinear8bitLt(target.in_features, target.out_features, bias=bias, **kwargs)
                elif isinstance(target, peft.tuners.lora.layer.Linear) and self.peft_config.enable_lora is None:
                    print("Hello1")
                    new_module = Linear(target.in_features, target.out_features, bias=bias, **kwargs)
                elif self.peft_config.enable_lora is not None:
                    print("Hello2")
                    kwargs.update({"enable_lora": self.peft_config.enable_lora})
                    if isinstance(target, Conv1D):
                        in_features, out_features = (
                            target.weight.ds_shape if hasattr(target.weight, "ds_shape") else target.weight.shape
                        )
                    else:
                        in_features, out_features = target.in_features, target.out_features
                        if kwargs["fan_in_fan_out"]:
                            warnings.warn(
                                "fan_in_fan_out is set to True but the target module is not a Conv1D. "
                                "Setting fan_in_fan_out to False."
                            )
                            kwargs["fan_in_fan_out"] = False
                    new_module = Linear(in_features, out_features, bias=bias, **kwargs)
                else:
                    # Add a fallback or error message here
                    raise ValueError("No valid condition met for creating a new module.")
                self._replace_module(parent, target_name, new_module, target)
        if not is_target_modules_in_base_model:
            raise ValueError(
                f"Target modules {self.peft_config.target_modules} not found in the base model. "
                f"Please check the target modules and try again."
            )

    def _get_submodules(self, key):
        parent = self.model.get_submodule(".".join(key.split(".")[:-1]))
        target_name = key.split(".")[-1]
        target = self.model.get_submodule(key)
        return parent, target, target_name

    def _replace_module(self, parent_module, child_name, new_module, old_module):
        setattr(parent_module, child_name, new_module)
        new_module.weight = old_module.weight
        if old_module.bias is not None:
            new_module.bias = old_module.bias
        if getattr(old_module, "state", None) is not None:
            new_module.state = old_module.state
            new_module.to(old_module.weight.device)

    def __getattr__(self, name: str):
        """Forward missing attributes to the wrapped module."""
        try:
            return super().__getattr__(name)  # defer to nn.Module's logic
        except AttributeError:
            return getattr(self.model, name)

    @property
    def modules_to_save(self):
        return None

    def get_peft_config_as_dict(self, inference: bool = False):
        config = {k: v.value if isinstance(v, Enum) else v for k, v in asdict(self.peft_config).items()}
        if inference:
            config["inference_mode"] = True
        return config

    def _set_adapter_layers(self, enabled=True):
        for module in self.model.modules():
            if isinstance(module, LoraLayer):
                module.disable_adapters = False if enabled else True

    def enable_adapter_layers(self):
        self._set_adapter_layers(enabled=True)

    def disable_adapter_layers(self):
        self._set_adapter_layers(enabled=False)

class LoraModel(torch.nn.Module):
    """
    Creates Low Rank Adapter (Lora) model from a pretrained transformers model.

    """

    def __init__(self, config, model):
        super().__init__()
        self.peft_config = config
        self.model = model
        self._find_and_replace()
        mark_only_lora_as_trainable(self.model, self.peft_config.bias)
        self.forward = self.model.forward

    def _find_and_replace(self):
        loaded_in_8bit = getattr(self.model, "is_loaded_in_8bit", False)
        if loaded_in_8bit and not is_bnb_available():
            raise ImportError(
                "To use Lora with 8-bit quantization, please install the `bitsandbytes` package. "
                "You can install it with `pip install bitsandbytes`."
            )

        # -- 新增：檢查是否為多任務設定 --
        #   這邊假設 MultiTaskLoraConfig 裡面有 tasks 這個參數
        is_multi_task_config = False
        if hasattr(self.peft_config, "tasks") and self.peft_config.tasks:
            # tasks不為 None 且不為空清單，就視為多任務
            is_multi_task_config = True

        is_target_modules_in_base_model = False

        kwargs = {
            "r": self.peft_config.r,
            "lora_alpha": self.peft_config.lora_alpha,
            "lora_dropout": self.peft_config.lora_dropout,
            "fan_in_fan_out": self.peft_config.fan_in_fan_out,
            "merge_weights": self.peft_config.merge_weights or self.peft_config.inference_mode,
        }

        key_list = [key for key, _ in self.model.named_modules()]
        for key in key_list:
            if isinstance(self.peft_config.target_modules, str):
                # 若 target_modules 是字串 => 使用 regex fullmatch
                target_module_found = re.fullmatch(self.peft_config.target_modules, key)
            else:
                # 若 target_modules 是清單 => 用 endswith(".xxx") 檢查
                target_module_found = any(key.endswith("." + target_key) for target_key in self.peft_config.target_modules)

            if target_module_found:
                if not is_target_modules_in_base_model:
                    is_target_modules_in_base_model = True

                parent, target, target_name = self._get_submodules(key)
                bias = (target.bias is not None)

                # 8-bit quantization:
                if loaded_in_8bit and isinstance(target, bnb.nn.Linear8bitLt):
                    kwargs.update(
                        {
                            "has_fp16_weights": target.state.has_fp16_weights,
                            "memory_efficient_backward": target.state.memory_efficient_backward,
                            "threshold": target.state.threshold,
                            "index": target.index,
                        }
                    )
                    # 同樣可以再分辨是否多任務
                    if self.peft_config.enable_lora is None:
                        if is_multi_task_config:
                            # 這裡示範直接丟給你的 MultiTask 8bit linear
                            new_module = MultiTaskLinear8bitLt(
                                target.in_features,
                                target.out_features,
                                bias=bias,
                                tasks=self.peft_config.tasks,
                                **kwargs,
                            )
                        else:
                            new_module = Linear8bitLt(
                                target.in_features, target.out_features, bias=bias, **kwargs
                            )
                    else:
                        kwargs.update({"enable_lora": self.peft_config.enable_lora})
                        if is_multi_task_config:
                            # 多任務 + merged
                            new_module = MultiTaskMergedLinear8bitLt(
                                target.in_features,
                                target.out_features,
                                bias=bias,
                                tasks=self.peft_config.tasks,
                                **kwargs,
                            )
                        else:
                            new_module = MergedLinear8bitLt(
                                target.in_features, target.out_features, bias=bias, **kwargs
                            )

                # 不是 8-bit 的情況
                elif isinstance(target, peft.tuners.lora.layer.Linear) and self.peft_config.enable_lora is None:
                    # 原本就已經是 LoRA 的線性層
                    # 研究需修改的部分
                    if is_multi_task_config:
                        new_module = MultiTaskLinearS1TE(
                            in_features=target.in_features,
                            out_features=target.out_features,
                            tasks=self.peft_config.tasks,
                            shared_mode=getattr(self.peft_config, "shared_mode", "matrix"),
                            bias=bias,
                            name=key,
                            **kwargs,  # 可能還有 fan_in_fan_out 等
                        )
                    else:
                        new_module = Linear(
                            target.in_features, target.out_features, bias=bias, **kwargs
                        )

                elif self.peft_config.enable_lora is not None:
                    kwargs.update({"enable_lora": self.peft_config.enable_lora})
                    if isinstance(target, Conv1D):
                        in_features, out_features = (
                            target.weight.ds_shape
                            if hasattr(target.weight, "ds_shape")
                            else target.weight.shape
                        )
                    else:
                        in_features, out_features = target.in_features, target.out_features

                        if kwargs["fan_in_fan_out"]:
                            warnings.warn(
                                "fan_in_fan_out is set to True but the target module is not a Conv1D. "
                                "Setting fan_in_fan_out to False."
                            )
                            kwargs["fan_in_fan_out"] = False

                    # 根據是否多任務，替換成不同的 Linear
                    if is_multi_task_config:
                        # 你可在這裡加入對 shared_mode, task_r_dict 等參數的處理
                        new_module = MultiTaskLinear(
                            in_features=target.in_features,
                            out_features=target.out_features,
                            tasks=self.peft_config.tasks,
                            r_shared=kwargs["r"],
                            lora_alpha_shared=kwargs["lora_alpha"],
                            lora_alpha_task=kwargs["lora_alpha"],
                            lora_dropout=kwargs["lora_dropout"],
                            shared_mode=getattr(self.peft_config, "shared_mode", "matrix"),
                            trainable_scale_shared=getattr(self.peft_config, "trainable_scale_shared", False),
                            trainable_scale_per_task=getattr(self.peft_config, "trainable_scale_per_task", False),
                            use_task_mask=getattr(self.peft_config, "use_task_mask", False),
                            use_shared_mask=getattr(self.peft_config, "use_shared_mask", False),
                            bias=bias,
                            **kwargs,  # 可能還有 fan_in_fan_out 等
                        )
                    else:
                        new_module = Linear(in_features, out_features, bias=bias, **kwargs)

                else:
                    # Add a fallback or error message here
                    raise ValueError("No valid condition met for creating a new module.")

                # 替換模組
                self._replace_module(parent, target_name, new_module, target)

        if not is_target_modules_in_base_model:
            raise ValueError(
                f"Target modules {self.peft_config.target_modules} not found in the base model. "
                f"Please check the target modules and try again."
            )

    def _get_submodules(self, key):
        parent = self.model.get_submodule(".".join(key.split(".")[:-1]))
        target_name = key.split(".")[-1]
        target = self.model.get_submodule(key)
        return parent, target, target_name

    def _replace_module(self, parent_module, child_name, new_module, old_module):
        setattr(parent_module, child_name, new_module)
        new_module.weight = old_module.weight
        if old_module.bias is not None:
            new_module.bias = old_module.bias
        if getattr(old_module, "state", None) is not None:
            new_module.state = old_module.state
            new_module.to(old_module.weight.device)

    def __getattr__(self, name: str):
        """Forward missing attributes to the wrapped module."""
        try:
            return super().__getattr__(name)  # defer to nn.Module's logic
        except AttributeError:
            return getattr(self.model, name)

    @property
    def modules_to_save(self):
        return None

    def get_peft_config_as_dict(self, inference: bool = False):
        config = {k: v.value if isinstance(v, Enum) else v for k, v in asdict(self.peft_config).items()}
        if inference:
            config["inference_mode"] = True
        return config

    def _set_adapter_layers(self, enabled=True):
        for module in self.model.modules():
            if isinstance(module, LoraLayer):
                module.disable_adapters = False if enabled else True

    def enable_adapter_layers(self):
        self._set_adapter_layers(enabled=True)

    def disable_adapter_layers(self):
        self._set_adapter_layers(enabled=False)

# Below code is based on https://github.com/microsoft/LoRA/blob/main/loralib/layers.py
# and modified to work with PyTorch FSDP


#  ------------------------------------------------------------------------------------------
#  Copyright (c) Microsoft Corporation. All rights reserved.
#  Licensed under the MIT License (MIT). See LICENSE in the repo root for license information.
#  ------------------------------------------------------------------------------------------


# had to adapt it for `lora_only` to work
def mark_only_lora_as_trainable(model: nn.Module, bias: str = "none") -> None:
    for n, p in model.named_parameters():
        if "lora_" not in n:
            p.requires_grad = False
    if bias == "none":
        return
    elif bias == "all":
        for n, p in model.named_parameters():
            if "bias" in n:
                p.requires_grad = True
    elif bias == "lora_only":
        for m in model.modules():
            if isinstance(m, LoraLayer) and hasattr(m, "bias") and m.bias is not None:
                m.bias.requires_grad = True
    else:
        raise NotImplementedError

class ScaleNoSave(torch.autograd.Function):
    @staticmethod
    def forward(ctx, lora_out, weight):      # lora_out: (B,T,C), weight: (1) or (1,C)
        ctx.save_for_backward(lora_out, weight)  # 只存 weight, 很小
        return lora_out * weight                # forward 跟普通乘一樣

    @staticmethod
    def backward(ctx, grad_out):
        lora_out, weight = ctx.saved_tensors     # 只有 weight 很小
        # grad w.r.t lora_out ➜ just scale
        grad_lora = grad_out * weight
        # grad w.r.t weight  ➜ sum(grad_out * lora_out)
        grad_w = (grad_out * lora_out).sum(dim=(0,1), keepdim=True)
        return grad_lora, grad_w

class LoraLayer:
    def __init__(
        self,
        r: int,
        lora_alpha: int,
        lora_dropout: float,
        merge_weights: bool,
    ):
        self.r = r
        self.lora_alpha = lora_alpha
        # Optional dropout
        if lora_dropout > 0.0:
            self.lora_dropout = nn.Dropout(p=lora_dropout)
        else:
            self.lora_dropout = lambda x: x
        # Mark the weight as unmerged
        self.merged = False
        self.merge_weights = merge_weights
        self.disable_adapters = False

class Linear(nn.Linear, LoraLayer):
    # Lora implemented in a dense layer
    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.0,
        fan_in_fan_out: bool = False,  # Set this to True if the layer to replace stores weight like (fan_in, fan_out)
        merge_weights: bool = True,
        **kwargs,
    ):
        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        LoraLayer.__init__(self, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, merge_weights=merge_weights)

        self.fan_in_fan_out = fan_in_fan_out
        self.lora_mask = nn.Parameter(torch.ones(out_features), requires_grad=False)
        # Actual trainable parameters
        if r > 0:
            self.lora_A = nn.Linear(in_features, r, bias=False)
            self.lora_B = nn.Linear(r, out_features, bias=False)
            self.scaling = self.lora_alpha / self.r
            # Freezing the pre-trained weight matrix
            self.weight.requires_grad = False
            self.is_prune = True
        self.reset_parameters()
        if fan_in_fan_out:
            self.weight.data = self.weight.data.T

    def reset_parameters(self):
        nn.Linear.reset_parameters(self)
        if hasattr(self, "lora_A"):
            # initialize A the same way as the default for nn.Linear and B to zero
            nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B.weight)

    def train(self, mode: bool = True):
        nn.Linear.train(self, mode)
        self.lora_A.train(mode)
        self.lora_B.train(mode)
        if not mode and self.merge_weights and not self.merged:
            # Merge the weights and mark it
            if self.r > 0:
                self.weight.data += (
                    transpose(self.lora_B.weight @ self.lora_A.weight, self.fan_in_fan_out) * self.scaling
                )
            self.merged = True
        elif self.merge_weights and self.merged:
            # Make sure that the weights are not merged
            if self.r > 0:
                self.weight.data -= (
                    transpose(self.lora_B.weight @ self.lora_A.weight, self.fan_in_fan_out) * self.scaling
                )
            self.merged = False

    def eval(self):
        nn.Linear.eval(self)
        self.lora_A.eval()
        self.lora_B.eval()

    def forward(self, x: torch.Tensor):
        if self.disable_adapters:
            if self.r > 0 and self.merged:
                self.weight.data -= (
                    transpose(self.lora_B.weight @ self.lora_A.weight, self.fan_in_fan_out) * self.scaling
                )
                self.merged = False
            result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
        elif self.r > 0 and not self.merged:
            result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
            if self.r > 0:
                # Ensure consistent data types
                lora_output = self.lora_B(self.lora_A(self.lora_dropout(x).to(self.lora_A.weight.dtype))) * self.scaling
                result += lora_output.to(result.dtype)
        else:
            result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
        if hasattr(self, 'lora_mask'):
            result *= self.lora_mask.reshape(1, 1, -1)
        return result

class MultiTaskLinear(nn.Module):
    """
    同時支援：
      1. 共享 LoRA A,B + pruning mask (lora_shared_mask)
      2. 多任務各自的 LoRA A,B + pruning mask (lora_tasks_mask)
      3. 多種 shared_mode 的合併策略 (matrix / matrixv2 / addition / lora_only)
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        # -- 下面是 LoRA / 多任務的參數 --
        tasks: Optional[list] = None,
        r_shared: int = 0,                   # 共享分支的 rank
        r_task_dict: Optional[Dict[str,int]] = None,  # 每個任務的 rank (若空則用 r_shared)
        lora_alpha_shared: float = 1.0,
        lora_alpha_task: float = 1.0,
        lora_dropout: float = 0.0,
        shared_mode: str = "matrix",
        trainable_scale_shared: bool = False,
        trainable_scale_per_task: bool = False,
        # -- pruning 相關 --
        use_task_mask: bool = False,
        use_shared_mask: bool = False,  # <--- 新增：是否使用 shared_lora 的遮罩
        # -- 其他可能的參數，例如 fan_in_fan_out, bias, ...
        bias: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.tasks = tasks
        self.shared_mode = shared_mode
        self.r_shared = r_shared
        self.r_task_dict = r_task_dict or {}

        # 是否對共享也做mask
        self.use_task_mask = use_task_mask
        self.use_shared_mask = use_shared_mask

        self.linear = nn.Linear(in_features, out_features, bias=bias)

        # Dropout module for LoRA branch
        self.lora_dropout = (
            nn.Dropout(lora_dropout) if lora_dropout > 0.0 else nn.Identity()
        )

        # 共享 LoRA
        self.lora_shared_A = None
        self.lora_shared_B = None
        self.lora_shared_scale = (
            nn.Parameter(torch.tensor(lora_alpha_shared, dtype=torch.float))
            if trainable_scale_shared
            else lora_alpha_shared
        )

        # 新增：共享 mask
        self.lora_shared_mask = None

        if r_shared > 0:
            self.lora_shared_A = nn.Parameter(
                torch.zeros((r_shared, in_features))
            )
            self.lora_shared_B = nn.Parameter(
                torch.zeros((out_features, r_shared))
            )

            if self.use_shared_mask:
                # 在輸出維度上做遮罩
                # 可視需求設為 requires_grad=True 或 =False
                self.lora_shared_mask = nn.Parameter(
                    torch.ones((out_features,)), requires_grad=False
                )

        # 多任務 LoRA
        self.lora_tasks_A = None
        self.lora_tasks_B = None
        self.lora_task_scale = None
        self.lora_tasks_mask = None

        if tasks is not None and len(tasks) > 0 and shared_mode != "lora_only":
            # 初始化 per-task 的 A,B
            self.lora_tasks_A = nn.ParameterDict()
            self.lora_tasks_B = nn.ParameterDict()

            # 每個任務對應縮放，可能是參數也可能是常數
            if trainable_scale_per_task:
                self.lora_task_scale = nn.ParameterDict()
            else:
                self.lora_task_scale = {}

            # 若要對每個任務使用單獨 mask
            if self.use_task_mask:
                self.lora_tasks_mask = nn.ParameterDict()

            for task in tasks:
                r_task = self.r_task_dict.get(task, r_shared)
                # A: (r_task, in_features), B: (out_features, r_task)
                A = nn.Parameter(torch.zeros((r_task, in_features)))
                B = nn.Parameter(torch.zeros((out_features, r_task)))
                self.lora_tasks_A[task] = A
                self.lora_tasks_B[task] = B

                if trainable_scale_per_task:
                    self.lora_task_scale[task] = nn.Parameter(
                        torch.tensor(lora_alpha_task, dtype=torch.float)
                    )
                else:
                    self.lora_task_scale[task] = lora_alpha_task

                if self.use_task_mask:
                    # 這裡示範「只在輸出維度上做遮罩」
                    mask = nn.Parameter(
                        torch.ones((out_features,)), requires_grad=False
                    )
                    self.lora_tasks_mask[task] = mask

        # shared_mode == "addition" 的話，需要一個 LayerNorm
        if self.shared_mode == "addition":
            self.lora_norm = nn.LayerNorm(out_features)

        # 用於 merge/unmerge 檢查
        self.merged = False

        # 初始化權重
        self.reset_parameters()

    def reset_parameters(self):
        # 重設 main linear
        self.linear.reset_parameters()

        # 共享 A / B
        if self.lora_shared_A is not None:
            nn.init.kaiming_uniform_(self.lora_shared_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_shared_B)

        # 多任務 A / B
        if self.lora_tasks_A is not None:
            for task in self.lora_tasks_A:
                nn.init.kaiming_uniform_(
                    self.lora_tasks_A[task], a=math.sqrt(5)
                )
                nn.init.zeros_(self.lora_tasks_B[task])

    def merge(self):
        """
        將 LoRA 權重合回 self.linear.weight 中 (W <- W + deltaW)，
        這在推理 (inference) 模式可能會用到。
        注意：此處若要套用 mask，需要確定你想在 merge 時怎樣處理被 mask=0 的維度。
        """
        if self.merged or self.r_shared <= 0:
            return
        delta_weight = 0
        # 先加共享
        if self.lora_shared_A is not None:
            # (out_features, in_features) = B@A
            raw_delta = self.lora_shared_B @ self.lora_shared_A
            if self.lora_shared_mask is not None:
                # lora_shared_mask shape = [out_features]
                # => expand to [out_features, 1] for broadcasting
                mask = self.lora_shared_mask.unsqueeze(1)
                raw_delta = raw_delta * mask

            delta_weight = raw_delta * float(self.lora_shared_scale)

        # 若需要，也可把所有任務的 A,B 都合併進去（看你實務要不要一次合所有任務）
        # ...
        self.linear.weight.data += delta_weight
        self.merged = True

    def unmerge(self):
        """
        還原 self.linear.weight 到合併前的狀態 (W <- W - deltaW)。
        """
        if not self.merged or self.r_shared <= 0:
            return
        raw_delta = self.lora_shared_B @ self.lora_shared_A
        if self.lora_shared_mask is not None:
            mask = self.lora_shared_mask.unsqueeze(1)
            raw_delta = raw_delta * mask
        delta_weight = raw_delta * float(self.lora_shared_scale)

        self.linear.weight.data -= delta_weight
        self.merged = False

    def forward(self, x: torch.Tensor, task_inputs: Optional[Dict[str, torch.Tensor]] = None):
        """
        這裡預期:
          - x: 主輸入，最終要算 "共享 + 任務" 輸出
          - task_inputs: dict, 形如 {task_name: x_for_that_task}，若每個任務需要不同的輸入張量
            (有些情況下你可能只用同一個 x，但這裡先保留彈性)

        回傳: 
          - (base + shared_lora, dict_of_task_outputs)

        具體要怎麼組合：依據 self.shared_mode 來做
        """
        # 主 linear
        pretrained_out = self.linear(x)

        # 如果沒有任何 LoRA，就直接回傳
        if (self.r_shared <= 0) and (not self.lora_tasks_A):
            return pretrained_out, None

        # dropout
        dropped_x = self.lora_dropout(x)

        # 先算「共享」的 LoRA 增量
        lora_shared = 0
        if self.r_shared > 0 and self.lora_shared_A is not None:
            lora_shared = (dropped_x @ self.lora_shared_A.T) @ self.lora_shared_B.T
            # prune mask
            if self.lora_shared_mask is not None:
                # shape = [out_features]
                lora_shared = lora_shared * self.lora_shared_mask.view(1, -1)
            lora_shared = lora_shared * float(self.lora_shared_scale)

        # 如果沒有任務，就只回傳共享的結果
        if not self.tasks:
            out = pretrained_out + lora_shared
            return out, None

        # 否則要加上各任務的分支
        lora_tasks_out = {}
        for task in self.tasks:
            # 取得該任務輸入 (若未提供就用 x)
            task_x = dropped_x if (task_inputs is None or task not in task_inputs) else self.lora_dropout(task_inputs[task])
            A = self.lora_tasks_A[task]
            B = self.lora_tasks_B[task]
            scale_t = self.lora_task_scale[task]  # 可能是 constant or param

            # 計算任務增量
            lora_task = (task_x @ A.T) @ B.T
            lora_task = lora_task * float(scale_t)

            # 如要做 pruning，乘上 mask
            if self.use_task_mask and self.lora_tasks_mask is not None:
                mask = self.lora_tasks_mask[task].view(1, -1)  # (1, out_features)
                lora_task = lora_task * mask

            # 與 base 做結合，取決於 shared_mode
            if self.shared_mode == "matrix":
                # 不加 shared_lora
                # => 每個任務最終結果 = pretrained_out + lora_task
                lora_tasks_out[task] = pretrained_out + lora_task

            elif self.shared_mode == "matrixv2":
                # 先加共享 lora_shared，再加任務 lora
                # => 每個任務最終結果 = pretrained_out + lora_shared + lora_task
                lora_tasks_out[task] = pretrained_out + lora_shared + lora_task

            elif self.shared_mode in ("addition", "add"):
                # 先單獨放進 dict，後面再 sum
                # 這裡先存 "pretrained_out + lora_task"
                lora_tasks_out[task] = pretrained_out + lora_task

            elif self.shared_mode == "lora_only":
                # 只使用任務的 lora，不使用 shared
                # => out = pretrained_out + lora_task
                lora_tasks_out[task] = pretrained_out + lora_task
            else:
                raise NotImplementedError(f"Unknown shared_mode={self.shared_mode}")

        # 如果是 addition 模式：需要將所有任務的輸出加總起來，然後做一個 layer norm
        if self.shared_mode == "addition":
            # 加總所有任務的 "pretrained_out + task_lora" => 形狀 [num_tasks, batch, hidden]
            stacked = torch.stack(list(lora_tasks_out.values()), dim=0)
            sum_ = torch.sum(stacked, dim=0)   # shape = [batch, hidden]
            # layer norm
            lora_shared = self.lora_norm(sum_)

        # 最終 main_output = pretrained_out + shared_lora (除了 matrixv2 以外)
        if self.shared_mode == "matrix":
            main_output = pretrained_out + lora_shared
        elif self.shared_mode == "matrixv2":
            main_output = pretrained_out + lora_shared
        elif self.shared_mode in ("addition", "add"):
            main_output = pretrained_out + lora_shared
        elif self.shared_mode == "lora_only":
            main_output = pretrained_out

        return main_output, lora_tasks_out

class MultiTaskLinearS1TE(nn.Linear, LoraLayer):
    """
    Multi-task 版本的 Linear:
    - 單一共享分支 (lora_A, lora_B) 用於所有任務
    - 多任務私有分支 (lora_tasks_A, lora_tasks_B) 可選，用於各任務獨立的 LoRA 調整
    - 保留原先 pruning 機制 (lora_mask)
    - 在 forward 內，依據 cur_task 只輸出 base + shared_lora + 該任務的增量
    """

    shared_lora_weights_dict = {}
    specific_lora_weights_dict = {}

    def __init__(
        self,
        in_features: int,
        out_features: int,
        # ---- 原本的單一 LoRA 設定 ----
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.0,
        fan_in_fan_out: bool = False,  # Set this to True if the layer to replace stores weight like (fan_in, fan_out)
        merge_weights: bool = True,
        # ---- 新增多任務相關參數 ----
        tasks: Optional[List[str]] = None,
        shared_mode: str = "matrix",  # 預留參數，這裡先不動它
        name: str = "",               # 層的名稱，用於辨識不同任務或模組
        **kwargs,
    ):
        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        LoraLayer.__init__(self, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, merge_weights=merge_weights)

        self.fan_in_fan_out = fan_in_fan_out
        # 原先的 pruning mask
        self.lora_mask = nn.Parameter(torch.ones(out_features), requires_grad=False)

        self.tasks = tasks
        self.shared_mode = shared_mode
        self.name = name

        self.lora_A = None
        self.lora_B = None
        self.scaling = None
        self.weight.requires_grad = False
        self.scaling = self.lora_alpha / self.r
        self.is_prune = True

        self.has_lora = True

        if self.has_lora and r > 0:
            self.lora_A = nn.Linear(in_features, r, bias=False)
            self.lora_B = nn.Linear(r, out_features, bias=False)
            self.scaling = self.lora_alpha / self.r
            self.weight.requires_grad = False
        else:
            self.lora_A = None
            self.lora_B = None

        self.lora_tasks_A = None
        self.lora_tasks_B = None
        if self.has_lora and self.tasks is not None and len(self.tasks) > 0:
            self.lora_tasks_A = nn.ModuleDict()
            self.lora_tasks_B = nn.ModuleDict()
            for task in tasks:
                A = nn.Linear(in_features, r, bias=False)
                B = nn.Linear(r, out_features, bias=False)
                A.weight.requires_grad = True
                B.weight.requires_grad = True
                self.lora_tasks_A[task] = A
                self.lora_tasks_B[task] = B

        # 當前任務名稱（可由外部呼叫時動態切換）
        self.cur_task = None

        # 任務嵌入向量（可用於 gating 或 attention-based routing）
        self.task_embedding = None

        # gating function，用來控制 LoRA routing 的策略（例如 softmax、top-k mask）
        self.gate_fn = None
        self.task_embedding_dim = 1024
        self.gate_fn =  nn.Sequential(
            nn.Linear(self.task_embedding_dim, 2),
            nn.Sigmoid()  # 給一個範圍在 0~1 的 gating weight
        )

        self.reset_parameters()

        if fan_in_fan_out:
            self.weight.data = self.weight.data.T

    # [MOD #1] 設定目前處理的任務資訊
    def set_current_task(self, task_name: str, task_embedding: torch.Tensor):
        """
        設定當前任務名稱與對應的任務嵌入（task embedding），
        用於後續的 gating 機制。

        參數：
            task_name (str): 任務識別名稱（可用於 log、debug）
            task_embedding (Tensor): shape 為 (1, 1, D)，將 broadcast 給所有 token
        """
        self.cur_task = task_name
        self.task_embedding = task_embedding  # 後續在 forward 中使用到

    
    # [MOD #2] 設定 gating function（可為 softmax、top-k 等）
    def set_gate_fn(self, gate_fn: Callable[[torch.Tensor], torch.Tensor]):
        """
        設定 gating function，用於決定每個 token 使用哪個共享 LoRA。
        通常輸入為 (B, N, D)，輸出為 (B, N, 1)。

        參數：
            gate_fn (Callable): 函式，例如 softmax 或其他自定義邏輯
        """
        self.gate_fn = gate_fn

    def reset_parameters(self):
        nn.Linear.reset_parameters(self)
        if hasattr(self, "lora_A") and self.lora_A is not None:
            nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        if hasattr(self, "lora_B") and self.lora_B is not None:
            nn.init.zeros_(self.lora_B.weight)

        if hasattr(self, "lora_tasks_A") and self.lora_tasks_A is not None:
            for task in self.lora_tasks_A:
                nn.init.kaiming_uniform_(self.lora_tasks_A[task].weight, a=math.sqrt(5))
                nn.init.zeros_(self.lora_tasks_B[task].weight)

    def train(self, mode: bool = True):
        nn.Linear.train(self, mode)
        if hasattr(self, "lora_A") and self.lora_A is not None:
            self.lora_A.train(mode)
        if hasattr(self, "lora_B") and self.lora_B is not None:
            self.lora_B.train(mode)

        if hasattr(self, "lora_tasks_A") and self.lora_tasks_A is not None:
            for task in self.lora_tasks_A:
                self.lora_tasks_A[task].train(mode)
                self.lora_tasks_B[task].train(mode)

        if not mode and self.merge_weights and not self.merged:
            if self.r > 0:
                delta = (self.lora_B.weight @ self.lora_A.weight) * self.scaling
                self.weight.data += transpose(delta, self.fan_in_fan_out)
            self.merged = True
        elif self.merge_weights and self.merged:
            if self.r > 0:
                delta = (self.lora_B.weight @ self.lora_A.weight) * self.scaling
                self.weight.data -= transpose(delta, self.fan_in_fan_out)
            self.merged = False

    def eval(self):
        nn.Linear.eval(self)
        if self.lora_A is not None:
            self.lora_A.eval()
        if self.lora_B is not None:
            self.lora_B.eval()
        if self.lora_tasks_A is not None:
            for task in self.lora_tasks_A:
                self.lora_tasks_A[task].eval()
                self.lora_tasks_B[task].eval()
            
    def fused_lora_forward(self, x, A, B, dropout, scaling, gate_weight):
        x = dropout(x)
        x = A(x)
        x = B(x)
        x = x * scaling
        x = x * gate_weight.to(x.dtype)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        輸出 = base + gated shared LoRA + task-specific LoRA（若有）

        - base: 原始 linear 層輸出
        - shared LoRA: 以 task embedding 經過 gate function 得到權重，動態調整共享 LoRA 的貢獻
        - task-specific LoRA: 針對指定任務的增量調整（若 cur_task 有設定）

        備註：
        - 如果 disable_adapters 為 True，則僅使用 base + pruning，不套用任何 LoRA。
        - pruning mask 會在最後套用於輸出結果。
        """
        # === [1] 若停用 LoRA adapters，僅使用 base linear 輸出 ===
        if self.disable_adapters:
            if self.r > 0 and self.merged:  # 若已 merge，需要先 unmerge
                delta = (self.lora_B.weight @ self.lora_A.weight) * self.scaling
                self.weight.data -= transpose(delta, self.fan_in_fan_out)
                self.merged = False
            result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
            result *= self.lora_mask.reshape(1, 1, -1)
            return result

        # === [2] 計算 gating 權重（shared + specific LoRA 的使用比例）===
        # gate_output = None
        # with torch.no_grad():

        # gate_output = self.gate_fn(self.task_embedding)  # shape: (B, 2)
        
        # shared_weight = gate_output[0]
        # specific_weight = gate_output[1]

        # shared_weight = torch.ones_like(gate_output[0])
        # specific_weight = torch.ones_like(gate_output[1])

        shared_weight = torch.tensor(1.0)   
        specific_weight = torch.tensor(1.0)  

        # 儲存該層該任務的 gating weight（可視覺化或記錄）
        if self.cur_task is not None:
            # layer_idx = find_layer_vit(self.name)  # 例如 "layer_3.query" → 3
            layer_idx = find_layer_swin(self.name)
            if layer_idx not in self.shared_lora_weights_dict:
                self.shared_lora_weights_dict[layer_idx] = {}
            self.shared_lora_weights_dict[layer_idx][self.cur_task] = shared_weight.mean().item()

            if layer_idx not in self.specific_lora_weights_dict:
                self.specific_lora_weights_dict[layer_idx] = {}
            self.specific_lora_weights_dict[layer_idx][self.cur_task] = specific_weight.mean().item()

        # === [3 + 4] Base + Shared LoRA + Specific LoRA ===
        result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)

        if self.has_lora and self.r > 0 and not self.merged:
            # === Shared LoRA ===
            xt_shared = x.to(self.lora_A.weight.dtype)

            def shared_fused(inp):
                return self.fused_lora_forward(
                    inp,
                    self.lora_A,
                    self.lora_B,
                    self.lora_dropout,
                    self.scaling,
                    shared_weight,
                )

            lora_shared = checkpoint(shared_fused, xt_shared, use_reentrant=False)
            result += lora_shared.to(result.dtype)

            # === Specific LoRA（if exists） ===
            if (
                self.cur_task is not None and
                self.lora_tasks_A is not None and
                self.cur_task in self.lora_tasks_A
            ):
                A_t = self.lora_tasks_A[self.cur_task]
                B_t = self.lora_tasks_B[self.cur_task]
                xt_spec = x.to(A_t.weight.dtype)

                def task_fused(inp):
                    return self.fused_lora_forward(
                        inp,
                        A_t,
                        B_t,
                        self.lora_dropout,
                        self.scaling,
                        specific_weight,
                    )

                lora_spec = checkpoint(task_fused, xt_spec, use_reentrant=False)
                result += lora_spec.to(result.dtype)

        # === [5] 套用 pruning mask（channel mask）===
        result *= self.lora_mask.reshape(1, 1, -1)

        return result

class MultiTaskLinearMOE(nn.Linear, LoraLayer):
    """
    Multi-task 版本的 Linear:
    - 單一共享分支 (lora_A, lora_B) 用於所有任務
    - 多任務私有分支 (lora_tasks_A, lora_tasks_B) 可選，用於各任務獨立的 LoRA 調整
    - 保留原先 pruning 機制 (lora_mask)
    - 在 forward 內，依據 cur_task 只輸出 base + shared_lora + 該任務的增量
    """

    # 儲存前一層的輸出，用於 token-wise gating 的路由依據
    prev_x = {}

    # 全域記錄每層、每個 task 的 LoRA 使用統計
    layerwise_lora_usage = defaultdict(lambda: defaultdict(lambda: None))

    def __init__(
        self,
        in_features: int,
        out_features: int,
        # ---- 原本的單一 LoRA 設定 ----
        r: int = 0,                       # LoRA 的 rank，r=0 表示不用 LoRA
        lora_alpha: int = 1,             # LoRA scaling 的參數
        lora_dropout: float = 0.0,       # LoRA dropout 機率
        fan_in_fan_out: bool = False,    # 若設為 True，代表該層的權重格式為 (fan_in, fan_out)，需轉置
        merge_weights: bool = True,      # 訓練/推論時是否 merge LoRA 權重

        # ---- 新增多任務相關參數 ----
        num_shared_lora: int = 3,        # 共享的 LoRA 組數（用於多任務或 gating）
        shared_mode: str = "matrix",     # 未來擴充用途，目前保留
        name: str = "",                  # 層的名稱，用於辨識不同任務或模組
        **kwargs,
    ):
        # 初始化 nn.Linear 層與 LoraLayer 層的基底
        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        LoraLayer.__init__(self, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, merge_weights=merge_weights)

        # 儲存初始化參數
        self.num_shared_lora = num_shared_lora
        self.fan_in_fan_out = fan_in_fan_out
        self.shared_mode = shared_mode
        self.name = name

        # 用於遮罩輸出的權重（在 pruning 模式下）
        self.lora_mask = nn.Parameter(torch.ones(out_features), requires_grad=False)

        # 冻結原始 Linear 權重，不進行梯度更新
        self.weight.requires_grad = False

        # 是否啟用 pruning 或 LoRA depends on r
        self.is_prune = True if r > 0 else False

        # 預設初始化
        self.lora_A_list = None
        self.lora_B_list = None
        self.scaling = 1                 # LoRA scaling factor，會依據 alpha/r 計算
        self.lora_dropout = None         # LoRA dropout 模組

        # ---- 初始化多組共享 LoRA 組件 ----
        if r > 0:
            # 建立多組 (A, B) 線性轉換：每個 LoRA 為 A: in→r, B: r→out
            self.lora_A_list = nn.ModuleList([
                nn.Linear(in_features, r, bias=False) for _ in range(num_shared_lora)
            ])
            self.lora_B_list = nn.ModuleList([
                nn.Linear(r, out_features, bias=False) for _ in range(num_shared_lora)
            ])
            self.scaling = self.lora_alpha / self.r
            self.lora_dropout = nn.Dropout(lora_dropout)
        else:
            # 若未啟用 LoRA
            self.lora_A_list = None
            self.lora_B_list = None
            self.is_prune = False

        # 每個任務可對應自己的 LoRA routing/gate 權重
        self.task_lora_weights = None

        # 當前任務名稱（可由外部呼叫時動態切換）
        self.cur_task = None

        # 任務嵌入向量（可用於 gating 或 attention-based routing）
        self.task_embedding = None

        # gating function，用來控制 LoRA routing 的策略（例如 softmax、top-k mask）
        # self.gate_fn = None
        self.task_embedding_dim = 1024
        self.gate_fn =  nn.Sequential(
            nn.Linear(self.task_embedding_dim, self.num_shared_lora),
            nn.Softmax(dim=-1)  # 輸出是每個共享 LoRA 的選擇機率
        )

        # 初始化原始 Linear 層權重（包含 bias）
        self.reset_parameters()

        # 若啟用 fan_in_fan_out 模式，轉置權重來配合參數格式
        if fan_in_fan_out:
            self.weight.data = self.weight.data.T

    # [MOD #1] 設定目前處理的任務資訊
    def set_current_task(self, task_name: str, task_embedding: torch.Tensor):
        """
        設定當前任務名稱與對應的任務嵌入（task embedding），
        用於後續的 token-wise gating 機制。

        參數：
            task_name (str): 任務識別名稱（可用於 log、debug）
            task_embedding (Tensor): shape 為 (1, 1, D)，將 broadcast 給所有 token
        """
        self.cur_task = task_name
        self.task_embedding = task_embedding  # 後續在 forward 中會與 prev_x 相加

    
    # [MOD #2] 設定 gating function（可為 softmax、top-k 等）
    def set_gate_fn(self, gate_fn: Callable[[torch.Tensor], torch.Tensor]):
        """
        設定 gating function，用於決定每個 token 使用哪個共享 LoRA。
        通常輸入為 (B, N, D)，輸出為 (B, N, num_shared_lora)。

        參數：
            gate_fn (Callable): 函式，例如 softmax 或其他自定義邏輯
        """
        self.gate_fn = gate_fn

    def reset_parameters(self):
        """
        初始化 Linear 層與 LoRA 層的權重：

        - nn.Linear 的權重使用預設初始化（通常是 kaiming uniform）
        - lora_A_list：使用 kaiming uniform（符合 Linear 層慣例）
        - lora_B_list：初始化為 0（確保一開始不影響 base weight）
        """
        nn.Linear.reset_parameters(self)

        if hasattr(self, "lora_A_list") and self.lora_A_list is not None:
            for A, B in zip(self.lora_A_list, self.lora_B_list):
                nn.init.kaiming_uniform_(A.weight, a=math.sqrt(5))
                nn.init.zeros_(B.weight)

    def train(self, mode: bool = True):
        """
        設定訓練模式或推論模式：

        - 對 Linear 層本身呼叫 train()
        - 同步設定所有 LoRA 子模組為相同模式
        - 若啟用 merge_weights，則在推論模式時自動合併權重進 base weight
        """
        nn.Linear.train(self, mode)

        if self.lora_A_list is not None:
            for A, B in zip(self.lora_A_list, self.lora_B_list):
                A.train(mode)
                B.train(mode)

        # 推論模式且啟用 merge_weights：合併 LoRA 權重進 base
        if not mode and self.merge_weights and not self.merged:
            if self.is_prune:
                delta = sum(
                    (B.weight @ A.weight) * self.scaling for A, B in zip(self.lora_A_list, self.lora_B_list)
                )
                self.weight.data += transpose(delta, self.fan_in_fan_out)
            self.merged = True

        # 返回訓練模式時：解除合併，還原 base weight
        elif self.merge_weights and self.merged:
            if self.is_prune:
                delta = sum(
                    (B.weight @ A.weight) * self.scaling for A, B in zip(self.lora_A_list, self.lora_B_list)
                )
                self.weight.data -= transpose(delta, self.fan_in_fan_out)
            self.merged = False

    def eval(self):
        """
        將模型切換到 `eval` 模式（不進行訓練）：

        - Linear 層與所有 LoRA 子模組都設定為 eval 狀態
        - 不會處理 merge_weights（這邏輯留給 train(mode=False) 處理）
        """
        nn.Linear.eval(self)

        if self.lora_A_list is not None:
            for A, B in zip(self.lora_A_list, self.lora_B_list):
                A.eval()
                B.eval()


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        forward 過程：
        - 若 disable_adapters 為 True，則僅使用原始 Linear 層權重（可選擇解除 merge）
        - 否則依據 task_embedding 與前層輸出計算 gate，動態選擇多個共享 LoRA 加權後的組合
        - 最後加上 base + LoRA + pruning mask
        """
        
        # --- 1. 完全不用 LoRA，只走 base layer ---
        if self.disable_adapters:
            # 如果原本 merge 過，要先扣掉
            if self.r > 0 and self.merged:
                delta = sum(
                    (B.weight @ A.weight) * self.scaling
                    for A, B in zip(self.lora_A_list, self.lora_B_list)
                )
                self.weight.data -= transpose(delta, self.fan_in_fan_out)
                self.merged = False

            # 原始 Linear 層前向運算
            result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)

            # pruning mask：控制哪些維度輸出
            result *= self.lora_mask.reshape(1, 1, -1)
            return result

        # --- 2. 確認 gating 所需參數已設定 ---
        if self.task_embedding is None or self.gate_fn is None:
            raise ValueError("task_embedding 或 gate_fn 尚未設定")

        # 取得當前 layer index（例如 "layer_3.query" → 3）
        layer_idx = find_layer(self.name)

        # 若為 attention 的 query 層，儲存前一層輸出 x（做 gating 用）
        if "query" in self.name:
            MultiTaskLinearMOE.prev_x[f"layer_{layer_idx}"] = x

        # 取得這層的輸入作為 gate 的條件（可用 task_embedding 做互動）
        gate_x = MultiTaskLinearMOE.prev_x[f"layer_{layer_idx}"]

        # 利用 gating function 對 (x + task embedding) 做 routing 選擇
        # → shape: (batch_size, seq_len, num_shared_lora)
        gate_input = gate_x + self.task_embedding
        weights = self.gate_fn(gate_input)       # 可為 softmax、top-k、ReLU + mask 等
        self.task_lora_weights = weights         # token-wise routing 權重

        # （Optional） 累積 token-wise gating 結果：每層 + 每個任務
        with torch.no_grad():

            if "query" in self.name:

                task = self.cur_task or "unknown"

                # 加總 batch 與 token 維度：得到每個 LoRA branch 的總和
                usage_vector = weights.sum(dim=(0, 1))  # shape: (num_lora,)

                # 若首次出現，初始化為 zero tensor
                if MultiTaskLinearMOE.layerwise_lora_usage[f"layer_{layer_idx}"][task] is None:
                    MultiTaskLinearMOE.layerwise_lora_usage[f"layer_{layer_idx}"][task] = usage_vector.clone()
                else:
                    MultiTaskLinearMOE.layerwise_lora_usage[f"layer_{layer_idx}"][task] += usage_vector

        # --- 3. 執行 base 層的前向計算 ---
        result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)

        # --- 4. 加上所有共享 LoRA 層的加權輸出 ---
        if self.r > 0 and not self.merged:
            if self.task_lora_weights is None:
                raise ValueError("task_lora_weights 尚未設定")

            for i in range(self.num_shared_lora):
                # LoRA A: 將輸入 x 投影至低維 r
                lora_out = self.lora_A_list[i](self.lora_dropout(x).to(self.lora_A_list[i].weight.dtype))

                # LoRA B: 將低維特徵轉回 out_features，並做 scaling
                lora_out = self.lora_B_list[i](lora_out) * self.scaling

                # 取得對應的 gate 權重，對每個 token 加權
                gate_weight = self.task_lora_weights[:, :, i].unsqueeze(-1)  # (B, N, 1)
                result += lora_out * gate_weight  # broadcasting 加權加總

        # --- 5. 最後再套用 pruning mask ---
        result *= self.lora_mask.reshape(1, 1, -1)

        return result

if is_bnb_available():

    class Linear8bitLt(bnb.nn.Linear8bitLt, LoraLayer):
        # Lora implemented in a dense layer
        def __init__(
            self,
            in_features,
            out_features,
            r: int = 0,
            lora_alpha: int = 1,
            lora_dropout: float = 0.0,
            **kwargs,
        ):
            bnb.nn.Linear8bitLt.__init__(
                self,
                in_features,
                out_features,
                bias=kwargs.get("bias", True),
                has_fp16_weights=kwargs.get("has_fp16_weights", True),
                memory_efficient_backward=kwargs.get("memory_efficient_backward", False),
                threshold=kwargs.get("threshold", 0.0),
                index=kwargs.get("index", None),
            )
            LoraLayer.__init__(self, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, merge_weights=False)
            # Actual trainable parameters
            if r > 0:
                self.lora_A = nn.Linear(in_features, r, bias=False)
                self.lora_B = nn.Linear(r, out_features, bias=False)
                self.scaling = self.lora_alpha / self.r
                # Freezing the pre-trained weight matrix
                self.weight.requires_grad = False
                self.lora_mask = nn.Parameter(torch.ones(out_features), requires_grad=False)
                self.is_prune = True
            self.reset_parameters()

        def reset_parameters(self):
            if hasattr(self, "lora_A"):
                # initialize A the same way as the default for nn.Linear and B to zero
                nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
                nn.init.zeros_(self.lora_B.weight)

        def forward(self, x: torch.Tensor):
            result = super().forward(x)
            # mask = (self.weight.data != 0).to(dtype=self.lora_A.weight.data.dtype)
            if self.disable_adapters:
                return result
            elif self.r > 0:
                if not torch.is_autocast_enabled():
                    expected_dtype = result.dtype

                    if x.dtype != torch.float32:
                        x = x.float()
                    output = self.lora_B(self.lora_A(self.lora_dropout(x))).to(expected_dtype) * self.scaling
                    result += output
                else:
                    output = self.lora_B(self.lora_A(self.lora_dropout(x))) * self.scaling
                    result += output
            if hasattr(self, 'lora_mask'):
                result *= self.lora_mask.reshape(1, 1, -1)
            return result

def freeze_lora_parameters_by_mask(model):
    """
    為模型中的每個 LoRA 層，使用 functools.partial 註冊勾子，
    令梯度在反向傳播時被各自的 expanded mask 遮罩。
    
    回傳一個字典 `hook_info`，裡面包含：
      - hook handle：可在未來解除勾子或進一步管理
      - expanded_mask：對應該層的展開後 mask（[out_features, 1]）
    """
    def grad_mask_hook(grad, mask):
        # grad.shape = [out_features, r]
        # mask.shape = [out_features, 1]
        return grad * mask

    hook_info = {}  # 用來記錄每個 submodule 的勾子資訊

    for name, module in model.named_modules():
        # 判斷是否具備 LoRA 權重跟 lora_mask
        # (這裡只以自定義的 Linear 類為例，實務中可能也有 8bitLt 等)
        if isinstance(module, Linear) and hasattr(module, "lora_B") and hasattr(module, "lora_mask"):
            # 確認 lora_mask 尺寸正確
            out_features = module.lora_B.weight.shape[0]
            if module.lora_mask is None or module.lora_mask.shape[0] != out_features:
                print(f"[Warning] submodule={name} lora_mask shape mismatch or None, skip.")
                continue
            
            # 擴張 mask（[out_features] -> [out_features,1]）
            expanded_mask = module.lora_mask[:, None].detach().to(module.lora_B.weight.device)

            # 使用 partial 將參數 mask 綁定到 hook 中
            hook_with_args = partial(grad_mask_hook, mask=expanded_mask)

            # 註冊 hook，並獲得 handle
            handle = module.lora_B.weight.register_hook(hook_with_args)

            # 將資訊存到 hook_info，方便後續管理或檢查
            hook_info[name] = {
                "handle": handle,
                "expanded_mask": expanded_mask
            }

            # print(f"Registered hook for submodule '{name}' with expanded_mask shape={expanded_mask.shape}")

    return hook_info

def freeze_lora_parameters_by_mask_multitask(model):
    """
    針對 MultiTaskLinear 中的每個 task 的 lora_B.weight，
    註冊對應的勾子，用 task 對應的 mask 來遮罩。
    """
    def grad_mask_hook(grad, mask):
        return grad * mask

    hook_info = {}

    for name, module in model.named_modules():
        if isinstance(module, MultiTaskLinear) and module.tasks is not None:
            for task in module.tasks:
                if (module.lora_tasks_B is not None) and (task in module.lora_tasks_B):
                    B_w = module.lora_tasks_B[task]
                    if module.use_task_mask and (module.lora_tasks_mask is not None):
                        # lora_tasks_mask[task] shape = [out_features]
                        # B_w.shape = [out_features, r_task]
                        # => expand to [out_features, 1]
                        mask = module.lora_tasks_mask[task].reshape(-1, 1).detach()
                        handle = B_w.register_hook(lambda g, m=mask: grad_mask_hook(g, m))
                        # 記錄 hook
                        hook_info[f"{name}.lora_tasks_B.{task}"] = {
                            "handle": handle,
                            "mask": mask
                        }
    return hook_info