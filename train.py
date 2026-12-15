"""
模型训练主脚本（同学 A）

功能
----
1. 一键训练三个模型（自建 CNN / ResNet18 / MobileNetV2），同一套数据划分、同一套增强；
2. 使用带类别权重的交叉熵损失缓解 nv 类占比 ~70% 的严重不平衡；
3. Adam 优化器 + ReduceLROnPlateau 学习率衰减 + EarlyStopping（按验证集 macro-F1 早停，
   而非只看 loss，这样对少数类更敏感）；
4. 保存每个 epoch 的训练曲线（loss / acc / macro-F1）到 ``outputs/history_*.json``，
   并保存带元数据（模型名、类别顺序、最优指标、训练配置）的权重到 ``checkpoints/``。

用法示例
--------
    python train.py --model ResNet18 --epochs 20
    python train.py --model all --epochs 20          # 依次训练三个模型
    python train.py --model MobileNetV2 --freeze-backbone   # 只微调分类头
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import (
    DATA_PROCESSED,
    PROJECT_ROOT,
    TARGET_CLASSES,
    compute_class_weights,
    get_dataloaders,
)
from src.models import MODEL_NAMES, MODEL_REGISTRY, count_parameters, get_model, resolve_model_name
from src.utils import CLASS_NAMES, CLASS_INFO

CHECKPOINT_DIR: Path = PROJECT_ROOT / "checkpoints"
OUTPUT_DIR: Path = PROJECT_ROOT / "outputs"


def set_seed(seed: int = 42) -> None:
    """固定随机种子，保证实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def configure_cpu_threads(device: torch.device) -> None:
    """CPU 训练时用满物理核心数；GPU 训练时留给数据加载即可。"""
    if device.type == "cuda":
        return
    cores = os.cpu_count() or 4
    # 超线程对卷积算子收益有限，取核数上限 16 可避免过度调度
    torch.set_num_threads(min(cores, 16))


def get_device(prefer: Optional[str] = None) -> torch.device:
    if prefer:
        return torch.device(prefer)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float, List[int], List[int]]:
    """在给定 DataLoader 上计算 (loss, acc, macro-F1, 预测, 标签)。"""
    model.eval()
    total_loss = 0.0
    total = 0
    all_preds: List[int] = []
    all_labels: List[int] = []

    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * inputs.size(0)
        total += inputs.size(0)
        all_preds.extend(outputs.argmax(dim=1).cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    avg_loss = total_loss / max(total, 1)
    acc = accuracy_score(all_labels, all_preds) if total else 0.0
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0) if total else 0.0
    return avg_loss, acc, macro_f1, all_preds, all_labels


def train_model(
    model_name: str = "ResNet18",
    epochs: Optional[int] = None,
    batch_size: int = 32,
    lr: Optional[float] = None,
    weight_decay: float = 1e-4,
    freeze_backbone: bool = False,
    num_workers: int = 0,
    patience: int = 6,
    seed: int = 42,
    device: Optional[str] = None,
    checkpoint_dir: Path = CHECKPOINT_DIR,
    output_dir: Path = OUTPUT_DIR,
) -> Dict:
    """训练单个模型，返回训练结果摘要（供 evaluate.py / 报告使用）。"""
    set_seed(seed)
    key = resolve_model_name(model_name)
    meta = MODEL_REGISTRY[key]

    if epochs is None:
        epochs = meta["default_epochs"]
    if lr is None:
        lr = meta["default_lr"]

    dev = get_device(device)
    configure_cpu_threads(dev)
    checkpoint_dir = Path(checkpoint_dir)
    output_dir = Path(output_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print(f"开始训练: {key}   (设备={dev}, epochs={epochs}, lr={lr}, batch_size={batch_size})")
    if freeze_backbone and key != "CustomCNN":
        print("          策略: 冻结骨干网络，仅微调分类头")
    print("=" * 72)

    train_loader, val_loader, _ = get_dataloaders(
        batch_size=batch_size,
        num_workers=num_workers,
    )

    # 由真实训练集分布计算类别权重（不再硬编码）
    weights_dict = compute_class_weights(DATA_PROCESSED / "train.csv")
    class_weights = torch.tensor(
        [weights_dict[cls] for cls in TARGET_CLASSES], dtype=torch.float32
    ).to(dev)
    print(f"[训练] 类别权重: { {k: round(v, 3) for k, v in weights_dict.items()} }")

    model = get_model(
        key,
        num_classes=len(CLASS_NAMES),
        pretrained=meta["pretrained"],
        freeze_backbone=freeze_backbone,
    ).to(dev)

    n_trainable = count_parameters(model, trainable_only=True)
    n_total = count_parameters(model, trainable_only=False)
    print(f"[训练] 参数量: 可训练 {n_trainable:,} / 总计 {n_total:,}")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-6)

    history: Dict[str, List[float]] = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "train_f1": [],
        "val_loss": [],
        "val_acc": [],
        "val_f1": [],
        "lr": [],
        "epoch_time_s": [],
    }

    best_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    patience_counter = 0
    train_start = time.time()

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        model.train()
        running_loss = 0.0
        total = 0
        train_preds: List[int] = []
        train_labels: List[int] = []

        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch:02d}/{epochs:02d} [Train]",
            leave=False,
            ncols=100,
        )
        for inputs, labels in progress:
            inputs = inputs.to(dev, non_blocking=True)
            labels = labels.to(dev, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            total += inputs.size(0)
            train_preds.extend(outputs.argmax(dim=1).detach().cpu().tolist())
            train_labels.extend(labels.detach().cpu().tolist())

        train_loss = running_loss / max(total, 1)
        train_acc = accuracy_score(train_labels, train_preds)
        train_f1 = f1_score(train_labels, train_preds, average="macro", zero_division=0)

        val_loss, val_acc, val_f1, _, _ = evaluate_loader(model, val_loader, criterion, dev)

        # 以验证集 macro-F1 作为早停与最优模型的判据
        scheduler.step(val_f1)
        current_lr = optimizer.param_groups[0]["lr"]
        epoch_time = time.time() - epoch_start

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["train_f1"].append(train_f1)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)
        history["lr"].append(current_lr)
        history["epoch_time_s"].append(epoch_time)

        improved = val_f1 > best_f1
        marker = " *" if improved else ""
        print(
            f"Epoch {epoch:02d}/{epochs:02d} ({epoch_time:5.1f}s)  "
            f"train loss={train_loss:.4f} acc={train_acc:.4f} f1={train_f1:.4f} | "
            f"val loss={val_loss:.4f} acc={val_acc:.4f} f1={val_f1:.4f}  lr={current_lr:.2e}{marker}"
        )

        if improved:
            best_f1 = val_f1
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"[训练] 验证指标连续 {patience} 个 epoch 未提升，提前停止（EarlyStopping）。")
                break

    total_time = time.time() - train_start
    model.load_state_dict(best_state)

    # ------------------------------------------------------------------ #
    # 保存权重（附带元数据，便于推理端校验类别顺序）
    # ------------------------------------------------------------------ #
    ckpt_path = checkpoint_dir / meta["checkpoint"]
    torch.save(
        {
            "model_name": key,
            "state_dict": best_state,
            "class_names": CLASS_NAMES,
            "img_size": 224,
            "val_acc": float(history["val_acc"][best_epoch - 1]),
            "val_f1": float(best_f1),
            "epoch": best_epoch,
            "config": {
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": lr,
                "weight_decay": weight_decay,
                "freeze_backbone": freeze_backbone,
                "seed": seed,
                "optimizer": "Adam",
                "scheduler": "ReduceLROnPlateau(mode=max, factor=0.5, patience=2)",
                "class_weights": {k: round(v, 4) for k, v in weights_dict.items()},
            },
        },
        ckpt_path,
    )
    print(f"[训练] 最优权重已保存: {ckpt_path}  (epoch={best_epoch}, val_F1={best_f1:.4f})")

    # ------------------------------------------------------------------ #
    # 保存训练曲线数据
    # ------------------------------------------------------------------ #
    history_path = output_dir / f"history_{key}.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_name": key,
                "display_name": meta["display_name"],
                "best_epoch": best_epoch,
                "best_val_f1": best_f1,
                "total_train_time_s": round(total_time, 1),
                "num_trainable_params": n_trainable,
                "num_total_params": n_total,
                "history": history,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"[训练] 训练曲线数据已保存: {history_path}")
    print(f"[训练] {key} 完成，总耗时 {total_time / 60:.1f} 分钟\n")

    return {
        "model_name": key,
        "display_name": meta["display_name"],
        "checkpoint": str(ckpt_path),
        "best_epoch": best_epoch,
        "best_val_f1": best_f1,
        "total_train_time_s": round(total_time, 1),
        "num_trainable_params": n_trainable,
        "num_total_params": n_total,
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="训练皮肤病变 4 分类模型")
    parser.add_argument(
        "--model",
        type=str,
        default="ResNet18",
        help=f"模型名: {MODEL_NAMES} 或 'all' 表示依次训练三个模型",
    )
    parser.add_argument("--epochs", type=int, default=None, help="训练轮数（默认取模型注册表配置）")
    parser.add_argument("--batch_size", type=int, default=32, help="批大小")
    parser.add_argument("--lr", type=float, default=None, help="学习率（默认取模型注册表配置）")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="权重衰减")
    parser.add_argument("--patience", type=int, default=6, help="EarlyStopping 耐心值")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader 进程数")
    parser.add_argument("--freeze-backbone", action="store_true", help="冻结骨干，仅训练分类头")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--device", type=str, default=None, help="cpu / cuda / cuda:0")
    args = parser.parse_args()

    if args.model.lower() == "all":
        model_names = MODEL_NAMES
    else:
        model_names = [resolve_model_name(args.model)]

    results = []
    for name in model_names:
        results.append(
            train_model(
                model_name=name,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
                freeze_backbone=args.freeze_backbone,
                num_workers=args.num_workers,
                patience=args.patience,
                seed=args.seed,
                device=args.device,
            )
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = OUTPUT_DIR / "train_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("=" * 72)
    print("全部训练完成，摘要：")
    for r in results:
        print(
            f"  {r['display_name']:<24s} best_epoch={r['best_epoch']:>3d}  "
            f"val_F1={r['best_val_f1']:.4f}  "
            f"耗时={r['total_train_time_s'] / 60:.1f}min  "
            f"可训练参数={r['num_trainable_params']:,}"
        )
    print(f"训练摘要已保存: {summary_path}")
    print("下一步: python evaluate.py --model all")


if __name__ == "__main__":
    main()
