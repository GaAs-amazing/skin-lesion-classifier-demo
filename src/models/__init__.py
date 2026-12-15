"""
模型工厂：根据名称返回对应的网络实例。

统一在此处维护「名称映射 + 权重文件名 + 默认超参数」，
避免 train.py / evaluate.py / src/predict.py 三处各自硬编码字符串。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

# 预训练权重缓存目录固定在项目内，避免受系统用户目录权限限制，
# 也方便把权重随项目一起拷贝到离线机器上复现实验。
_TORCH_CACHE = Path(__file__).resolve().parent.parent.parent / ".torch_cache"
if not os.environ.get("TORCH_HOME"):
    os.environ["TORCH_HOME"] = str(_TORCH_CACHE)

from src.models.custom_cnn import CustomCNN
from src.models.mobilenet import count_parameters as _count_mobilenet
from src.models.mobilenet import get_mobilenet_v2
from src.models.resnet import count_parameters as _count_resnet
from src.models.resnet import get_resnet18

# 模型注册表：key 为内部规范名
MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "CustomCNN": {
        "display_name": "自建CNN (Baseline)",
        "checkpoint": "custom_cnn.pth",
        "pretrained": False,
        "default_lr": 1e-3,
        # 从零训练收敛慢，需要更多 epoch
        "default_epochs": 15,
        "builder": CustomCNN,
    },
    "ResNet18": {
        "display_name": "ResNet18 (迁移学习)",
        "checkpoint": "resnet18.pth",
        "pretrained": True,
        "default_lr": 3e-4,
        "default_epochs": 12,
        "builder": get_resnet18,
    },
    "MobileNetV2": {
        "display_name": "MobileNetV2 (轻量化)",
        "checkpoint": "mobilenet_v2.pth",
        "pretrained": True,
        "default_lr": 3e-4,
        "default_epochs": 12,
        "builder": get_mobilenet_v2,
    },
}

MODEL_NAMES = list(MODEL_REGISTRY.keys())


def resolve_model_name(name: str) -> str:
    """把用户/前端传入的任意别名归一化为注册表中的规范名。

    支持前端下拉框的展示名（如 ``"ResNet18 (迁移学习)"``）与大小写混写。
    """
    if not name:
        return "ResNet18"

    raw = str(name).strip()
    if raw in MODEL_REGISTRY:
        return raw

    lowered = raw.lower()
    # 展示名精确匹配
    for key, meta in MODEL_REGISTRY.items():
        if meta["display_name"] == raw:
            return key
    # 关键字匹配（注意顺序：先 mobile 再 cnn，避免 "mobilenet" 被 "cnn" 误判）
    if "mobile" in lowered:
        return "MobileNetV2"
    if "resnet" in lowered:
        return "ResNet18"
    if "cnn" in lowered or "custom" in lowered or "自建" in raw or "baseline" in lowered:
        return "CustomCNN"

    raise ValueError(
        f"未知的模型名称: {name!r}；可选: {MODEL_NAMES} 或对应展示名 "
        f"{[m['display_name'] for m in MODEL_REGISTRY.values()]}"
    )


def get_model(
    model_name: str,
    num_classes: int = 4,
    pretrained: bool | None = None,
    freeze_backbone: bool = False,
) -> nn.Module:
    """构建模型实例。

    Parameters
    ----------
    model_name:
        规范名或别名（见 :func:`resolve_model_name`）。
    num_classes:
        分类数。
    pretrained:
        ``None`` 表示使用注册表中的默认值；显式传入则覆盖（推理时应传 False，
        因为要加载自己训练好的权重，没必要再下载 ImageNet 权重）。
    freeze_backbone:
        是否冻结骨干，只训练分类头（CustomCNN 不支持，会被忽略）。
    """
    key = resolve_model_name(model_name)
    meta = MODEL_REGISTRY[key]

    if pretrained is None:
        pretrained = meta["pretrained"]

    builder = meta["builder"]
    if key == "CustomCNN":
        return builder(num_classes=num_classes)
    return builder(
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
    )


def get_checkpoint_name(model_name: str) -> str:
    """返回该模型对应的权重文件名。"""
    return MODEL_REGISTRY[resolve_model_name(model_name)]["checkpoint"]


def get_display_name(model_name: str) -> str:
    """返回前端展示用名称。"""
    return MODEL_REGISTRY[resolve_model_name(model_name)]["display_name"]


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """统计参数量。"""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    for name in MODEL_NAMES:
        net = get_model(name, num_classes=4, pretrained=False)
        out = net(torch.randn(1, 3, 224, 224))
        print(
            f"{name:<12s} out={tuple(out.shape)}  "
            f"参数量={count_parameters(net, trainable_only=False):,}"
        )
