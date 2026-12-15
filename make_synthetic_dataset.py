"""
生成「可学习」的合成皮肤病变数据集，用于验证整条流水线。

⚠️ 用途说明
-----------
当前 ``data/raw/`` 里的图像与 HAM10000 标签无法对应（见 ``verify_dataset.py``
的排列检验报告），因此在真实数据上训练只会得到退化解。
本脚本生成一份**4 类可分**的合成图像数据集，唯一目的是证明
``dataset.py → train.py → evaluate.py → predict.py`` 这条链路
在数据本身可学习时能产出真实、合理的指标。

它**不是**课程要求的实验数据，也不能写进报告当作 HAM10000 的结果。

生成规则（每类有明确、可学习的外观差异）
----------------------------------------
* nv  ：浅棕色背景 + 单个深色圆形斑块
* mel ：深棕色背景 + 不规则（多叶）黑色斑块
* bkl ：偏黄背景 + 多个浅色小斑块
* bcc ：偏红背景 + 中心带高光的环状结构

用法
----
    python make_synthetic_dataset.py                  # 写入 data/synthetic_raw + data/synthetic_processed
    SKIN_DATA_RAW=... SKIN_DATA_PROCESSED=... python train.py --model all
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

PROJECT_ROOT = Path(__file__).resolve().parent

CLASSES = ["nv", "mel", "bkl", "bcc"]
CLASS_COUNTS = {"nv": 700, "mel": 300, "bkl": 300, "bcc": 200}
IMG_SIZE = 160


def _background(rng: np.random.Generator, base: np.ndarray, noise: float = 10.0) -> np.ndarray:
    arr = np.ones((IMG_SIZE, IMG_SIZE, 3), np.float32) * base
    arr += rng.normal(0, noise, arr.shape).astype(np.float32)
    return np.clip(arr, 0, 255)


def _draw_blob(draw: ImageDraw.ImageDraw, rng, center, radius, color, lobes=0):
    cx, cy = center
    if lobes <= 1:
        draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=color)
        return
    # 用多个交叠圆构成不规则形状（黑色素瘤的「边缘不规则」特征）
    for _ in range(lobes):
        dx, dy = rng.normal(0, radius * 0.35, 2)
        r = radius * rng.uniform(0.45, 0.85)
        draw.ellipse([cx + dx - r, cy + dy - r, cx + dx + r, cy + dy + r], fill=color)


def synth_image(cls: str, rng: np.random.Generator) -> Image.Image:
    """按类别生成一张有辨识度的合成「皮肤镜」图像。"""
    if cls == "nv":
        base = np.array([196, 152, 118], np.float32)          # 浅棕背景
        arr = _background(rng, base)
        img = Image.fromarray(arr.astype(np.uint8))
        d = ImageDraw.Draw(img)
        c = IMG_SIZE // 2 + rng.integers(-12, 12)
        _draw_blob(d, rng, (c, c + rng.integers(-8, 8)), rng.integers(22, 32), (92, 60, 44))

    elif cls == "mel":
        base = np.array([132, 96, 74], np.float32)            # 深棕背景
        arr = _background(rng, base, 14)
        img = Image.fromarray(arr.astype(np.uint8))
        d = ImageDraw.Draw(img)
        c = IMG_SIZE // 2 + rng.integers(-10, 10)
        _draw_blob(d, rng, (c, c), rng.integers(30, 42), (38, 22, 18), lobes=int(rng.integers(5, 9)))

    elif cls == "bkl":
        base = np.array([214, 190, 138], np.float32)          # 偏黄背景
        arr = _background(rng, base)
        img = Image.fromarray(arr.astype(np.uint8))
        d = ImageDraw.Draw(img)
        for _ in range(int(rng.integers(4, 8))):               # 多个浅色小斑块
            x, y = rng.integers(25, IMG_SIZE - 25, 2)
            r = rng.integers(9, 17)
            _draw_blob(d, rng, (x, y), r, (240, 224, 176))

    else:  # bcc
        base = np.array([188, 132, 130], np.float32)          # 偏红背景
        arr = _background(rng, base)
        img = Image.fromarray(arr.astype(np.uint8))
        d = ImageDraw.Draw(img)
        c = IMG_SIZE // 2
        r = int(rng.integers(30, 40))
        d.ellipse([c - r, c - r, c + r, c + r], outline=(120, 52, 54), width=8)
        d.ellipse([c - r // 3, c - r // 3, c + r // 3, c + r // 3], fill=(232, 208, 206))

    # 轻微模糊 + 加噪声，避免「合成图」过分离散，但仍保持类间差异
    img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.6, 1.6)))
    arr = np.asarray(img, np.float32) + rng.normal(0, 6, (IMG_SIZE, IMG_SIZE, 3))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def build(out_raw: Path, out_processed: Path, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    img_dir = out_raw / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    out_processed.mkdir(parents=True, exist_ok=True)

    rows = []
    counter = 0
    for cls in CLASSES:
        for _ in range(CLASS_COUNTS[cls]):
            counter += 1
            image_id = f"SYN_{counter:05d}"
            synth_image(cls, rng).save(img_dir / f"{image_id}.jpg", quality=92)
            rows.append({"image_id": image_id, "dx": cls})

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df.to_csv(out_raw / "HAM10000_metadata.csv", index=False)

    # 复用正式的分层划分逻辑，保证与真实数据完全一致的流程
    import sys

    sys.path.insert(0, str(PROJECT_ROOT))
    import os

    os.environ["SKIN_DATA_RAW"] = str(out_raw)
    os.environ["SKIN_DATA_PROCESSED"] = str(out_processed)

    from src.dataset import prepare_dataset_splits

    prepare_dataset_splits(
        metadata_path=out_raw / "HAM10000_metadata.csv",
        output_dir=out_processed,
    )

    info = {
        "note": "合成数据，仅用于验证代码链路，不可作为课程实验结果",
        "classes": CLASSES,
        "counts": CLASS_COUNTS,
        "image_size": IMG_SIZE,
        "seed": seed,
    }
    with open(out_raw / "SYNTHETIC_INFO.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(f"\n[合成数据] 已生成 {len(df)} 张图像 -> {img_dir}")
    print(f"[合成数据] 划分文件 -> {out_processed}")


def main() -> None:
    parser = argparse.ArgumentParser(description="生成可学习的合成数据集（仅用于链路验证）")
    parser.add_argument("--out_raw", type=str, default=str(PROJECT_ROOT / "data" / "synthetic_raw"))
    parser.add_argument("--out_processed", type=str, default=str(PROJECT_ROOT / "data" / "synthetic_processed"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    build(Path(args.out_raw), Path(args.out_processed), seed=args.seed)


if __name__ == "__main__":
    main()
