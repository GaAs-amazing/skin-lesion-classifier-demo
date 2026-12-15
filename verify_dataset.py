"""
数据集完整性自检脚本（同学 A）

⚠️ 为什么需要这个脚本
--------------------
早期版本 ``data/raw/HAM10000_metadata.csv`` 的标签与官方 HAM10000 不一致
（仅约 50% 样本标签正确），导致三个模型都退化为「只预测 nv」，
验证集准确率恰好等于 nv 的占比，macro-F1 ≈ 0.21。
本脚本把「数据是否可学习」量化出来，避免把数据问题误判成模型/超参问题。

三项检验
--------
1. **标签排列检验（permutation test）**
   用 24×24 原始像素 + 逻辑回归，对比「真实标签」与「打乱标签」的
   验证集表现。若真实标签并不优于随机打乱，说明标签与图像无关联。
2. **深度特征排列检验**
   用冻结的 ImageNet ResNet18 特征重复上面的检验，去掉手工特征的影响。
3. **数据来源与划分一致性**
   各类别样本数应与 HAM10000 官方元数据一致；train/val/test 之间
   image_id 不应重叠（无数据泄漏），且各子集类别比例与全集一致。

用法
----
    python verify_dataset.py                # 全部检验
    python verify_dataset.py --skip-deep    # 跳过较慢的深度特征检验
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset import (  # noqa: E402
    DATA_PROCESSED,
    IMAGENET_MEAN,
    IMAGENET_STD,
    METADATA_CSV,
    TARGET_CLASSES,
    build_image_index,
    read_image,
)

CLASSES = list(TARGET_CLASSES)
N_PER_CLASS_FAST = 120      # 浅层检验每类采样数
N_PER_CLASS_DEEP = 80       # 深度特征检验每类采样数


# --------------------------------------------------------------------------- #
# 工具：从 zip 读取并按目标尺寸缩放
# --------------------------------------------------------------------------- #
def iter_images(csv_name: str, n_per_class: int, size: int):
    """按类别均衡地从划分文件中取图，返回 (像素数组列表, 标签列表, image_id 列表)。"""
    df = pd.read_csv(DATA_PROCESSED / csv_name)
    index = build_image_index()

    pixels, labels, ids = [], [], []
    for label, cls in enumerate(CLASSES):
        for image_id in df[df["dx"] == cls]["image_id"].head(n_per_class):
            source, member = index[image_id]
            img = read_image(source, member).resize((size, size))
            pixels.append(np.asarray(img, dtype=np.float32) / 255.0)
            labels.append(label)
            ids.append(image_id)
    return pixels, labels, ids


def logistic_probe(X_tr, y_tr, X_va, y_va) -> Tuple[float, float]:
    """逻辑回归探针，返回 (accuracy, macro-F1)。"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score

    clf = LogisticRegression(max_iter=2000, alpha=1.0)
    clf.fit(X_tr, y_tr)
    pred = clf.predict(X_va)
    return accuracy_score(y_va, pred), f1_score(y_va, pred, average="macro", zero_division=0)


# --------------------------------------------------------------------------- #
# 检验 1：像素级标签排列检验
# --------------------------------------------------------------------------- #
def test_label_permutation_pixels(n_perm: int = 6, seed: int = 0) -> Dict:
    print("\n" + "=" * 70)
    print("检验 1/3：像素级标签排列检验（24×24 原始像素 + 逻辑回归）")
    print("=" * 70)

    px_tr, y_tr, _ = iter_images("train.csv", N_PER_CLASS_FAST, 24)
    px_va, y_va, _ = iter_images("val.csv", N_PER_CLASS_FAST, 24)
    X_tr = np.array([p.ravel() for p in px_tr], dtype=np.float32)
    X_va = np.array([p.ravel() for p in px_va], dtype=np.float32)

    real_acc, real_f1 = logistic_probe(X_tr, y_tr, X_va, y_va)
    print(f"[真实标签]      val acc = {real_acc:.4f}   macro-F1 = {real_f1:.4f}")

    rng = np.random.default_rng(seed)
    accs, f1s = [], []
    for i in range(n_perm):
        perm_acc, perm_f1 = logistic_probe(X_tr, rng.permutation(y_tr), X_va, y_va)
        accs.append(perm_acc)
        f1s.append(perm_f1)
        print(f"[打乱标签 {i + 1}/{n_perm}] val acc = {perm_acc:.4f}   macro-F1 = {perm_f1:.4f}")

    acc_mean, acc_std = float(np.mean(accs)), float(np.std(accs))
    f1_mean, f1_std = float(np.mean(f1s)), float(np.std(f1s))
    z_acc = (real_acc - acc_mean) / (acc_std + 1e-9)
    z_f1 = (real_f1 - f1_mean) / (f1_std + 1e-9)

    print(f"\n打乱基线：acc = {acc_mean:.4f} ± {acc_std:.4f},  macro-F1 = {f1_mean:.4f} ± {f1_std:.4f}")
    print(f"真实标签相对打乱基线：z(acc) = {z_acc:+.2f},  z(F1) = {z_f1:+.2f}")
    passed = z_acc > 3.0
    print(f"结论：{'✅ 标签与图像存在显著关联' if passed else '❌ 标签与图像无显著关联（数据不可学习）'}")

    return {
        "real_accuracy": round(float(real_acc), 4),
        "real_macro_f1": round(float(real_f1), 4),
        "null_accuracy_mean": round(acc_mean, 4),
        "null_accuracy_std": round(acc_std, 4),
        "null_macro_f1_mean": round(f1_mean, 4),
        "null_macro_f1_std": round(f1_std, 4),
        "z_accuracy": round(float(z_acc), 2),
        "z_macro_f1": round(float(z_f1), 2),
        "passed": bool(passed),
    }


# --------------------------------------------------------------------------- #
# 检验 2：深度特征排列检验（更有说服力，但更慢）
# --------------------------------------------------------------------------- #
def test_label_permutation_deep(n_perm: int = 5, seed: int = 0) -> Dict:
    print("\n" + "=" * 70)
    print("检验 2/3：深度特征标签排列检验（ImageNet ResNet18 特征 + 逻辑回归）")
    print("=" * 70)

    import os

    os.environ.setdefault("TORCH_HOME", str(ROOT / ".torch_cache"))

    import torch
    import torch.nn as nn
    import torchvision.models as models
    import torchvision.transforms as T

    torch.set_num_threads(min(os.cpu_count() or 4, 12))
    backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    backbone.fc = nn.Identity()
    backbone.eval()

    tf = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    def extract(csv_name: str):
        pixels, labels, _ = iter_images(csv_name, N_PER_CLASS_DEEP, 224)
        feats = []
        with torch.no_grad():
            for i in range(0, len(pixels), 32):
                batch = np.stack(pixels[i:i + 32]).transpose(0, 3, 1, 2)
                feats.append(backbone(torch.from_numpy(batch)).numpy())
        return np.concatenate(feats), np.array(labels)

    X_tr, y_tr = extract("train.csv")
    X_va, y_va = extract("val.csv")

    real_acc, real_f1 = logistic_probe(X_tr, y_tr, X_va, y_va)
    print(f"[真实标签]      val acc = {real_acc:.4f}   macro-F1 = {real_f1:.4f}")

    rng = np.random.default_rng(seed)
    accs, f1s = [], []
    for i in range(n_perm):
        perm_acc, perm_f1 = logistic_probe(X_tr, rng.permutation(y_tr), X_va, y_va)
        accs.append(perm_acc)
        f1s.append(perm_f1)
        print(f"[打乱标签 {i + 1}/{n_perm}] val acc = {perm_acc:.4f}   macro-F1 = {perm_f1:.4f}")

    acc_mean, acc_std = float(np.mean(accs)), float(np.std(accs))
    f1_mean, f1_std = float(np.mean(f1s)), float(np.std(f1s))
    z_acc = (real_acc - acc_mean) / (acc_std + 1e-9)

    # 特征相似度：真实不同病灶之间应较低
    norms = X_tr / (np.linalg.norm(X_tr, axis=1, keepdims=True) + 1e-9)
    sim = norms @ norms.T
    iu = np.triu_indices(len(norms), k=1)

    print(f"\n打乱基线：acc = {acc_mean:.4f} ± {acc_std:.4f}")
    print(f"真实标签相对打乱基线：z(acc) = {z_acc:+.2f}")
    print(f"特征两两余弦相似度：均值 {sim[iu].mean():.4f}，最大 {sim[iu].max():.4f}")
    passed = z_acc > 3.0
    print(f"结论：{'✅ 标签与图像存在显著关联' if passed else '❌ 标签与图像无显著关联（数据不可学习）'}")

    return {
        "real_accuracy": round(float(real_acc), 4),
        "real_macro_f1": round(float(real_f1), 4),
        "null_accuracy_mean": round(acc_mean, 4),
        "null_accuracy_std": round(acc_std, 4),
        "null_macro_f1_mean": round(f1_mean, 4),
        "z_accuracy": round(float(z_acc), 2),
        "feature_cosine_mean": round(float(sim[iu].mean()), 4),
        "feature_cosine_max": round(float(sim[iu].max()), 4),
        "passed": bool(passed),
    }


# --------------------------------------------------------------------------- #
# 检验 3：图像来源 + 划分一致性
# --------------------------------------------------------------------------- #
def test_image_provenance(n_sample: int = 40, seed: int = 0) -> Dict:
    print("\n" + "=" * 70)
    print("检验 3/3：数据来源与划分一致性")
    print("=" * 70)

    index = build_image_index()
    df = pd.read_csv(DATA_PROCESSED / "train.csv")
    sample = df.sample(min(n_sample, len(df)), random_state=seed)

    gaps, sizes = [], set()
    for image_id in sample["image_id"]:
        source, member = index[image_id]
        arr = np.asarray(read_image(source, member), np.float32) / 255.0
        sizes.add(arr.shape[:2])
        h, w, _ = arr.shape
        k = max(6, h // 24)
        corners = np.concatenate([
            arr[:k, :k].reshape(-1, 3), arr[:k, -k:].reshape(-1, 3),
            arr[-k:, :k].reshape(-1, 3), arr[-k:, -k:].reshape(-1, 3),
        ])
        center = arr[h // 2 - k:h // 2 + k, w // 2 - k:w // 2 + k].reshape(-1, 3)
        gaps.append(float(center.mean() - corners.mean()))

    gap_mean = float(np.mean(gaps))
    print(f"图像尺寸集合：{sorted(sizes)}")
    print(f"中心-四角亮度差：均值 {gap_mean:+.3f}（仅供参考，官方裁剪图病灶未必居中）")

    # HAM10000 官方 4 类样本数（来自 Dataverse 官方 metadata）
    official_counts = {"nv": 6705, "mel": 1113, "bkl": 1099, "bcc": 514}
    full_df = pd.read_csv(METADATA_CSV)
    actual_counts = {cls: int((full_df["dx"] == cls).sum()) for cls in CLASSES}
    counts_match = actual_counts == official_counts
    print(f"\n各类别样本数：{actual_counts}")
    print(f"官方参考值  ：{official_counts}")
    print(
        "结论："
        + (
            "✅ 与 HAM10000 官方标签分布一致"
            if counts_match
            else "⚠️ 与官方标签分布不一致，请核对 metadata 是否为官方版本"
        )
    )

    # 划分一致性
    split_ids = {}
    for name in ("train", "val", "test"):
        path = DATA_PROCESSED / f"{name}.csv"
        split_ids[name] = set(pd.read_csv(path)["image_id"])

    overlaps = {
        "train∩val": len(split_ids["train"] & split_ids["val"]),
        "train∩test": len(split_ids["train"] & split_ids["test"]),
        "val∩test": len(split_ids["val"] & split_ids["test"]),
    }
    no_leak = all(v == 0 for v in overlaps.values())
    print(f"\n划分重叠检查：{overlaps} -> {'✅ 无泄漏' if no_leak else '❌ 存在数据泄漏'}")

    proportions = {}
    for name in ("train", "val", "test"):
        d = pd.read_csv(DATA_PROCESSED / f"{name}.csv")
        proportions[name] = {
            cls: round(float((d["dx"] == cls).mean()), 4) for cls in CLASSES
        }
        print(f"  {name:<5s} 类别比例: {proportions[name]}")

    return {
        "center_corner_gap_mean": round(gap_mean, 4),
        "official_class_counts": official_counts,
        "actual_class_counts": actual_counts,
        "class_counts_match_official": bool(counts_match),
        "image_sizes": sorted([list(s) for s in sizes]),
        "split_overlaps": overlaps,
        "no_leakage": bool(no_leak),
        "split_class_proportions": proportions,
    }


# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="数据集完整性自检")
    parser.add_argument("--skip-deep", action="store_true", help="跳过深度特征检验（更快）")
    parser.add_argument("--out", type=str, default=str(Path(ROOT) / "outputs" / "dataset_check.json"))
    args = parser.parse_args()

    report = {
        "permutation_pixels": test_label_permutation_pixels(),
        "image_provenance": test_image_provenance(),
    }
    if not args.skip_deep:
        report["permutation_deep"] = test_label_permutation_deep()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    verdict = all(
        report[k]["passed"] for k in ("permutation_pixels",) if k in report
    ) and report["image_provenance"]["class_counts_match_official"] and report["image_provenance"]["no_leakage"]

    print("\n" + "=" * 70)
    print("总体结论")
    print("=" * 70)
    print(f"  标签/图像关联显著性 : {'通过' if report['permutation_pixels']['passed'] else '未通过'}")
    if "permutation_deep" in report:
        print(f"  深度特征交叉验证    : {'通过' if report['permutation_deep']['passed'] else '未通过'}")
    print(f"  类别分布与官方一致  : {'是' if report['image_provenance']['class_counts_match_official'] else '否'}")
    print(f"  划分无泄漏          : {'是' if report['image_provenance']['no_leakage'] else '否'}")
    print(f"\n完整报告已保存: {out_path}")
    if not report["permutation_pixels"]["passed"]:
        print(
            "\n⚠️ 当前 data/raw/ 中的图像与 HAM10000_metadata.csv 标签无法对应，\n"
            "   模型不可能学到有效特征。请重新获取原始 HAM10000 数据后再次运行本脚本，\n"
            "   然后执行: python train.py --model all && python evaluate.py --model all"
        )


if __name__ == "__main__":
    main()
