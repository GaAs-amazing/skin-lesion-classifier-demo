# checkpoints 说明

本目录存放**训练产出的模型权重**（`.pth`），由 `train.py` 自动生成。

## 权重文件命名

| 文件名 | 对应模型 | 是否使用预训练 |
| --- | --- | --- |
| `custom_cnn.pth` | 自建基线 CNN（4 层卷积） | 否，从零训练 |
| `resnet18.pth` | ResNet18 迁移学习 | 是，ImageNet 预训练后微调 |
| `mobilenet_v2.pth` | MobileNetV2 轻量化网络 | 是，ImageNet 预训练后微调 |

## 如何生成

在项目根目录（`skin-lesion-classifier/`）执行：

```bash
python train.py --model all          # 依次训练三个模型
python train.py --model ResNet18     # 只训练其中一个
```

**注意**：权重文件较大（ResNet18 约 45 MB），已在 `.gitignore` 中排除，
不适合提交到 Git。请本地训练生成，或按 README 说明从队友处获取。

## 权重内容

每个 `.pth` 保存的是一个字典，而不是裸的 `state_dict`：

```python
{
    "model_name": "ResNet18",
    "state_dict": {...},              # 模型参数
    "class_names": ["nv", "mel", "bkl", "bcc"],   # 类别顺序，推理端会校验
    "img_size": 224,
    "val_acc": 0.8572,
    "val_f1": 0.7950,
    "epoch": 9,                       # 最优 epoch
    "config": {...},                  # 训练超参数与类别权重
}
```

`src/predict.py` 与 `evaluate.py` 会自动兼容这种带元数据的格式，
也会兼容直接 `torch.save(model.state_dict(), ...)` 保存的裸权重。
