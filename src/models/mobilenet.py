"""
MobileNetV2 轻量化迁移学习模型

MobileNetV2 使用深度可分离卷积，参数量仅为 ResNet18 的一半左右，
用于对比「轻量化模型在医学图像分类上的性价比」：
在准确率接近时，参数量更小、CPU 推理更快的模型更适合真实部署。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as models


def _build_mobilenet_v2(pretrained: bool) -> nn.Module:
    """兼容 torchvision 新旧版本的权重加载接口。"""
    try:
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        return models.mobilenet_v2(weights=weights)
    except (AttributeError, TypeError):
        return models.mobilenet_v2(pretrained=pretrained)


def get_mobilenet_v2(num_classes: int = 4, pretrained: bool = True, freeze_backbone: bool = False) -> nn.Module:
    """构建 MobileNetV2，并替换分类头以适配 4 分类任务。"""
    model = _build_mobilenet_v2(pretrained=pretrained)

    if freeze_backbone:
        for name, param in model.named_parameters():
            if not name.startswith("classifier."):
                param.requires_grad = False

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, num_classes),
    )
    return model


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """统计参数量，便于在报告中对比三个模型的规模。"""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    net = get_mobilenet_v2(num_classes=4, pretrained=False)
    print("MobileNetV2 output shape:", net(torch.randn(2, 3, 224, 224)).shape)
    print("可训练参数量:", f"{count_parameters(net):,}")
