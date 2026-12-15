"""
模型评估脚本（同学 A）

在测试集上评估三个模型，输出可直接写进报告的对比材料：
* Accuracy / macro-Precision / macro-Recall / macro-F1 / weighted-F1；
* 每个类别的 Precision / Recall / F1 / Support（分类报告）；
* 混淆矩阵图片（每个模型一张 + 三模型对比总图）；
* 单张图像推理耗时（CPU / GPU 中实际使用的设备，多次测量取中位数）；
* 汇总表格 ``outputs/metrics_summary.csv`` + ``outputs/metrics_summary.json``；
* 训练曲线图 ``outputs/training_curves.png``（读取 train.py 产出的 history_*.json）。

用法
----
    python evaluate.py --model all
    python evaluate.py --model ResNet18
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # 无界面环境下保存图片

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tqdm import tqdm

from src.dataset import PROJECT_ROOT, TARGET_CLASSES, get_dataloaders
from src.models import (
    MODEL_NAMES,
    count_parameters,
    get_checkpoint_name,
    get_display_name,
    get_model,
    resolve_model_name,
)
from src.utils import CLASS_INFO, CLASS_NAMES

CHECKPOINT_DIR: Path = PROJECT_ROOT / "checkpoints"
OUTPUT_DIR: Path = PROJECT_ROOT / "outputs"

# 中文字体（Windows 自带），避免图中中文变成方块
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

CLASS_LABELS_CN = [f"{c}\n{CLASS_INFO[c]['name_cn']}" for c in CLASS_NAMES]


def load_trained_model(model_name: str, device: torch.device) -> nn.Module:
    """按 checkpoints/ 下的权重文件恢复模型。"""
    key = resolve_model_name(model_name)
    ckpt_path = CHECKPOINT_DIR / get_checkpoint_name(key)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"未找到权重文件: {ckpt_path}\n请先运行: python train.py --model {key}"
        )

    model = get_model(key, num_classes=len(CLASS_NAMES), pretrained=False)
    payload = torch.load(ckpt_path, map_location=device)

    # 兼容两种保存格式：纯 state_dict 或带元数据的 dict
    if isinstance(payload, dict) and "state_dict" in payload:
        state_dict = payload["state_dict"]
        saved_classes = payload.get("class_names")
        if saved_classes and list(saved_classes) != list(CLASS_NAMES):
            raise ValueError(
                f"{ckpt_path.name} 的类别顺序 {saved_classes} 与当前 {CLASS_NAMES} 不一致，"
                f"请重新训练以保证推理端标签映射正确。"
            )
    else:
        state_dict = payload

    model.load_state_dict(state_dict)
    model.to(device).eval()
    return model


@torch.no_grad()
def measure_latency(
    model: nn.Module, device: torch.device, img_size: int = 224, runs: int = 50
) -> Dict[str, float]:
    """测量单张图像端到端前向耗时（ms）。"""
    dummy = torch.randn(1, 3, img_size, img_size, device=device)

    # 预热，排除首次运行的内存分配与 kernel 编译开销
    for _ in range(5):
        model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()

    times: List[float] = []
    for _ in range(runs):
        start = time.perf_counter()
        model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000.0)

    arr = np.array(times)
    return {
        "latency_mean_ms": float(arr.mean()),
        "latency_median_ms": float(np.median(arr)),
        "latency_p95_ms": float(np.percentile(arr, 95)),
    }


def plot_confusion_matrix(
    cm: np.ndarray, model_display: str, out_path: Path, normalize: bool = False
) -> None:
    """绘制单个模型的混淆矩阵热力图。"""
    fig, ax = plt.subplots(figsize=(7.2, 6.0))

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        data = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
        annot = np.array([[f"{v:.2f}" for v in row] for row in data])
        fmt, cbar_label = "", "按行归一化比例"
    else:
        data = cm
        annot = cm
        fmt, cbar_label = "d", "样本数"

    sns.heatmap(
        data,
        annot=annot,
        fmt=fmt,
        cmap="Blues",
        cbar_kws={"label": cbar_label},
        xticklabels=CLASS_LABELS_CN,
        yticklabels=CLASS_LABELS_CN,
        square=True,
        linewidths=0.6,
        linecolor="white",
        ax=ax,
    )
    ax.set_title(f"混淆矩阵 — {model_display}", fontsize=13, pad=12)
    ax.set_xlabel("预测类别", fontsize=11)
    ax.set_ylabel("真实类别", fontsize=11)

    # 标注每类样本量，便于解释
    for i, cls in enumerate(CLASS_NAMES):
        ax.text(
            -0.75, i + 0.5, f"n={int(cm[i].sum())}",
            va="center", ha="center", fontsize=9, color="#555555",
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[评估] 混淆矩阵已保存: {out_path}")


def plot_training_curves(output_dir: Path = OUTPUT_DIR) -> Optional[Path]:
    """把三个模型的训练/验证曲线画成一张 2×2 图，供报告第 4 章使用。"""
    histories = sorted(output_dir.glob("history_*.json"))
    if not histories:
        print("[评估] 未找到 history_*.json，跳过训练曲线绘制。")
        return None

    records = []
    for path in histories:
        with open(path, "r", encoding="utf-8") as f:
            records.append(json.load(f))
    if not records:
        return None

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    ax_loss, ax_acc = axes[0]
    ax_f1, ax_lr = axes[1]
    colors = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e"]

    for idx, rec in enumerate(records):
        hist = rec["history"]
        color = colors[idx % len(colors)]
        label = rec.get("display_name", rec["model_name"])
        epochs = hist["epoch"]

        ax_loss.plot(epochs, hist["train_loss"], "--", color=color, alpha=0.65, label=f"{label} 训练")
        ax_loss.plot(epochs, hist["val_loss"], "-", color=color, marker=".", label=f"{label} 验证")
        ax_acc.plot(epochs, hist["val_acc"], "-", color=color, marker=".", label=label)
        ax_f1.plot(epochs, hist["val_f1"], "-", color=color, marker=".", label=label)
        ax_lr.plot(epochs, hist["lr"], "-", color=color, marker=".", label=label)

    ax_loss.set_title("损失曲线 (Loss)")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("CrossEntropy Loss")
    ax_loss.legend(fontsize=7, ncol=2)

    ax_acc.set_title("验证集准确率 (Val Accuracy)")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.legend(fontsize=8)

    ax_f1.set_title("验证集 Macro-F1")
    ax_f1.set_xlabel("Epoch")
    ax_f1.set_ylabel("Macro-F1")
    ax_f1.legend(fontsize=8)

    ax_lr.set_title("学习率变化 (ReduceLROnPlateau)")
    ax_lr.set_xlabel("Epoch")
    ax_lr.set_ylabel("Learning Rate")
    ax_lr.set_yscale("log")
    ax_lr.legend(fontsize=8)

    for ax in (ax_loss, ax_acc, ax_f1, ax_lr):
        ax.grid(alpha=0.3)

    fig.suptitle("三个模型的训练过程对比", fontsize=15)
    fig.tight_layout()
    out_path = output_dir / "training_curves.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[评估] 训练曲线已保存: {out_path}")
    return out_path


def plot_model_comparison(summary_df: pd.DataFrame, out_path: Path) -> None:
    """柱状图对比三个模型的 Accuracy / Macro-F1 / 参数量。"""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    names = summary_df["display_name"].tolist()
    x = np.arange(len(names))
    palette = ["#d62728", "#1f77b4", "#2ca02c"]

    panels = [
        ("accuracy", "测试集准确率 (Accuracy)", "{:.4f}"),
        ("macro_f1", "测试集 Macro-F1", "{:.4f}"),
        ("params_millions", "可训练参数量 (M)", "{:.2f}M"),
    ]
    for ax, (col, title, fmt) in zip(axes, panels):
        values = summary_df[col].tolist()
        bars = ax.bar(x, values, color=palette[: len(names)], width=0.6)
        ax.set_title(title, fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=9, rotation=12)
        ax.grid(axis="y", alpha=0.3)
        for bar, v in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                fmt.format(v),
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[评估] 模型对比图已保存: {out_path}")


def evaluate_model(
    model_name: str = "ResNet18",
    device: Optional[str] = None,
    output_dir: Path = OUTPUT_DIR,
    save_artifacts: bool = True,
) -> Dict:
    """在测试集上评估单个模型，返回指标字典。"""
    key = resolve_model_name(model_name)
    dev = torch.device(device) if device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 72)
    print(f"评估模型: {key}  (设备={dev})")
    print("=" * 72)

    _, _, test_loader = get_dataloaders(batch_size=32, num_workers=0)
    model = load_trained_model(key, dev)

    # 推理端不需要类别权重，用普通 CE 只统计 loss 数值
    criterion = nn.CrossEntropyLoss()

    all_preds: List[int] = []
    all_labels: List[int] = []
    all_probs: List[List[float]] = []
    total_loss = 0.0
    total = 0

    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc=f"Evaluating {key}", ncols=100, leave=False):
            inputs = inputs.to(dev)
            labels_dev = labels.to(dev)
            outputs = model(inputs)
            total_loss += criterion(outputs, labels_dev).item() * inputs.size(0)
            total += inputs.size(0)

            all_probs.extend(torch.softmax(outputs, dim=1).cpu().tolist())
            all_preds.extend(outputs.argmax(dim=1).cpu().tolist())
            all_labels.extend(labels.tolist())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_prob = np.array(all_probs)

    accuracy = accuracy_score(y_true, y_pred)
    macro_precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    # 按阈值 0.5 判定「高风险漏诊」：真实为恶性(mel/bcc)但被预测为良性
    malignant = {"mel", "bcc"}
    mal_idx = {CLASS_NAMES.index(c) for c in malignant}
    mal_mask = np.isin(y_true, list(mal_idx))
    missed = int(np.sum(mal_mask & ~np.isin(y_pred, list(mal_idx))))
    malignant_recall = (
        float(1.0 - missed / mal_mask.sum()) if mal_mask.sum() else float("nan")
    )

    latency = measure_latency(model, dev)
    n_params = count_parameters(model, trainable_only=False)

    print(f"\n[评估] {key} 测试集结果")
    print(f"  样本数          : {len(y_true)}")
    print(f"  Accuracy        : {accuracy:.4f}")
    print(f"  Macro Precision : {macro_precision:.4f}")
    print(f"  Macro Recall    : {macro_recall:.4f}")
    print(f"  Macro F1        : {macro_f1:.4f}")
    print(f"  Weighted F1     : {weighted_f1:.4f}")
    print(f"  恶性病变召回率  : {malignant_recall:.4f}  (mel+bcc, 漏诊 {missed} 例)")
    print(f"  单张推理耗时    : 中位数 {latency['latency_median_ms']:.2f} ms")

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        target_names=[f"{c} ({CLASS_INFO[c]['name_cn']})" for c in CLASS_NAMES],
        digits=4,
        zero_division=0,
    )
    print("\n分类报告:")
    print(report)

    per_class = {}
    for idx, cls in enumerate(CLASS_NAMES):
        mask = y_true == idx
        per_class[cls] = {
            "name_cn": CLASS_INFO[cls]["name_cn"],
            "support": int(mask.sum()),
            "precision": float(precision_score(y_true == idx, y_pred == idx, zero_division=0)),
            "recall": float(recall_score(y_true == idx, y_pred == idx, zero_division=0)),
            "f1": float(f1_score(y_true == idx, y_pred == idx, zero_division=0)),
        }

    result = {
        "model_name": key,
        "display_name": get_display_name(key),
        "num_test_samples": int(len(y_true)),
        "accuracy": float(accuracy),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "test_loss": float(total_loss / max(total, 1)),
        "malignant_recall": malignant_recall,
        "malignant_missed": missed,
        "num_total_params": int(n_params),
        "params_millions": round(n_params / 1e6, 3),
        **{k: round(v, 4) for k, v in latency.items()},
        "device": str(dev),
        "per_class": per_class,
    }

    if save_artifacts:
        output_dir.mkdir(parents=True, exist_ok=True)
        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
        plot_confusion_matrix(cm, result["display_name"], output_dir / f"confusion_matrix_{key}.png")
        plot_confusion_matrix(
            cm, result["display_name"], output_dir / f"confusion_matrix_{key}_normalized.png", normalize=True
        )

        with open(output_dir / f"report_{key}.txt", "w", encoding="utf-8") as f:
            f.write(f"模型: {key}\n")
            f.write(f"测试样本数: {len(y_true)}\n\n")
            f.write(report)
            f.write("\n\n关键指标\n")
            for k in ["accuracy", "macro_precision", "macro_recall", "macro_f1",
                      "weighted_f1", "malignant_recall", "latency_median_ms"]:
                f.write(f"  {k}: {result[k]}\n")

        # 保存逐样本预测，便于分析典型失败案例
        pd.DataFrame(
            {
                "image_id": test_loader.dataset.df["image_id"].tolist(),
                "true_label": [CLASS_NAMES[i] for i in y_true],
                "pred_label": [CLASS_NAMES[i] for i in y_pred],
                "correct": y_true == y_pred,
                "confidence": y_prob.max(axis=1).round(4),
            }
        ).to_csv(output_dir / f"predictions_{key}.csv", index=False)

    # 典型失败案例（置信度高但判错）
    wrong = np.where(y_true != y_pred)[0]
    if len(wrong) > 0:
        conf = y_prob[wrong].max(axis=1)
        top_wrong = wrong[np.argsort(-conf)[:5]]
        top_dir = output_dir / "error_cases" / key
        top_dir.mkdir(parents=True, exist_ok=True)
        image_ids = test_loader.dataset.df["image_id"].tolist()
        index_map = test_loader.dataset.image_index
        from src.dataset import read_image  # 统一兼容 zip 与解压目录

        cases = []
        for rank, i in enumerate(top_wrong, start=1):
            iid = image_ids[i]
            source, member = index_map[iid]
            img = read_image(source, member)
            out = top_dir / f"{rank:02d}_{iid}_true{CLASS_NAMES[y_true[i]]}_pred{CLASS_NAMES[y_pred[i]]}.jpg"
            img.save(out, quality=90)
            cases.append(
                {
                    "image_id": iid,
                    "true": CLASS_NAMES[y_true[i]],
                    "pred": CLASS_NAMES[y_pred[i]],
                    "confidence": round(float(y_prob[i].max()), 4),
                    "file": str(out),
                }
            )
        result["top_error_cases"] = cases
        print(f"[评估] 已导出 {len(cases)} 个高置信度错误案例到 {top_dir}")

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="评估皮肤病变 4 分类模型")
    parser.add_argument(
        "--model", type=str, default="all", help=f"模型名: {MODEL_NAMES} 或 'all'"
    )
    parser.add_argument("--device", type=str, default=None, help="cpu / cuda")
    parser.add_argument("--output_dir", type=str, default=str(OUTPUT_DIR))
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.model.lower() == "all":
        model_names = MODEL_NAMES
    else:
        model_names = [resolve_model_name(args.model)]

    results = []
    for name in model_names:
        try:
            results.append(evaluate_model(name, device=args.device, output_dir=output_dir))
        except FileNotFoundError as exc:
            print(f"[评估] 跳过 {name}: {exc}")

    if not results:
        print("[评估] 没有可评估的模型，请先运行 train.py。")
        return

    summary_df = pd.DataFrame(
        [{k: v for k, v in r.items() if k not in ("per_class", "top_error_cases")} for r in results]
    )
    columns = [
        "display_name", "accuracy", "macro_precision", "macro_recall", "macro_f1",
        "weighted_f1", "malignant_recall", "params_millions", "latency_median_ms",
    ]
    summary_df = summary_df[[c for c in columns if c in summary_df.columns]]
    summary_df.to_csv(output_dir / "metrics_summary.csv", index=False, encoding="utf-8-sig")

    with open(output_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    if len(summary_df) > 1:
        plot_model_comparison(summary_df, output_dir / "model_comparison.png")
    plot_training_curves(output_dir)

    print("\n" + "=" * 72)
    print("测试集汇总对比")
    print("=" * 72)
    print(summary_df.to_string(index=False))
    print(f"\n汇总表已保存: {output_dir / 'metrics_summary.csv'}")
    print(f"全部指标 JSON : {output_dir / 'metrics_summary.json'}")


if __name__ == "__main__":
    main()
