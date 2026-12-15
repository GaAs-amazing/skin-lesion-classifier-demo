"""
ResNet18 迁移学习模型

加载 ImageNet 预训练权重，并把最后的全连接层替换为适配 4 分类的分类头。
支持「冻结骨干 / 只训练分类头」的微调策略，用于对比实验中的参数配置差异。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as models


def _build_resnet18(pretrained: bool) -> nn.Module:
    """兼容 torchvision 新旧版本的权重加载接口。

    权重文件通过 ``TORCH_HOME`` 指向项目内 ``.torch_cache/`` 目录（见
    :mod:`src.models` 的初始化），因此离线环境下也能加载预训练权重。
    """
    try:
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        return models.resnet18(weights=weights)
    except (AttributeError, TypeError):  # 老版本 torchvision 只有 pretrained 参数
        return models.resnet18(pretrained=pretrained)


def get_resnet18(num_classes: int = 4, pretrained: bool = True, freeze_backbone: bool = False) -> nn.Module:
    """构建 ResNet18。

    Parameters
    ----------
    num_classes:
        分类数（本项目为 4）。
    pretrained:
        是否加载 ImageNet 预训练权重。
    freeze_backbone:
        为 True 时冻结除 ``fc`` 外的所有参数（只训练新分类头），
        可作为「微调策略」对比实验的一个配置。
    """
    model = _build_resnet18(pretrained=pretrained)

    if freeze_backbone:
        for name, param in model.named_parameters():
            if not name.startswith("fc."):
                param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes),
    )
    return model


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """统计参数量，便于在报告中对比三个模型的规模。"""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    net = get_resnet18(num_classes=4, pretrained=False)
    print("ResNet18 output shape:", net(torch.randn(2, 3, 224, 224)).shape)
    print("可训练参数量:", f"{count_parameters(net):,}")

    frozen = get_resnet18(num_classes=4, pretrained=False, freeze_backbone=True)
    print("冻结骨干后可训练参数量:", f"{count_parameters(frozen):,}")
