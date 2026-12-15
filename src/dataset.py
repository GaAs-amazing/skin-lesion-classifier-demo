"""
数据集处理与 PyTorch Dataset 定义（HAM10000，4 分类）

本模块负责同学 A 负责的数据侧全部工作：
1. 读取 ``data/raw/HAM10000_metadata.csv``，筛选出 nv / mel / bkl / bcc 4 类；
2. 按 70% / 15% / 15% 做分层抽样（Stratified Split），写出 train/val/test.csv 及划分统计；
3. 提供 ``SkinLesionDataset``：直接从 ``data/raw/*.zip`` 读取图像（不需解压），
   并应用与推理阶段严格一致的数据增强 / 预处理；
4. 提供 ``get_dataloaders`` / ``compute_class_weights`` 等供 train.py、evaluate.py 复用的工具函数。

设计要点
--------
* 路径全部以「项目根目录」为基准解析（``Path(__file__).resolve().parent.parent``），
  因此无论从仓库根目录还是从 ``skin-lesion-classifier/`` 目录启动脚本都能正确找到数据。
* zip 内部文件名索引只在构建 Dataset 时扫描一次（原实现在每次 ``__getitem__`` 里
  重新 ``namelist()`` 扫描，单张取图 O(n)，训练 1 万张图会慢一个数量级）。
* ``ZipFile`` 句柄按路径缓存并复用，避免每张图都重新打开压缩包。
"""

from __future__ import annotations

import json
import os
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import torchvision.transforms as transforms

# 既支持 `python -m src.dataset`，也支持直接 `python src/dataset.py`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import CLASS_NAMES, CLASS_TO_IDX

# --------------------------------------------------------------------------- #
# 路径常量
# --------------------------------------------------------------------------- #
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_RAW: Path = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED: Path = PROJECT_ROOT / "data" / "processed"
METADATA_CSV: Path = DATA_RAW / "HAM10000_metadata.csv"

# 允许通过环境变量把数据目录指向别处（例如换一份图像或放到磁盘其他位置），
# 默认仍然是项目内的 data/raw 与 data/processed。
DATA_RAW = Path(os.environ.get("SKIN_DATA_RAW", DATA_RAW)).resolve()
DATA_PROCESSED = Path(os.environ.get("SKIN_DATA_PROCESSED", DATA_PROCESSED)).resolve()


def _discover_zip_paths(raw_dir: Path = None) -> Tuple[Path, ...]:
    """自动发现 ``data/raw`` 下的图像压缩包（兼容官方两个 part 或单个 zip）。"""
    raw_dir = Path(raw_dir or DATA_RAW)
    if not raw_dir.is_dir():
        return ()
    zips = sorted(p for p in raw_dir.glob("*.zip") if "metadata" not in p.name.lower())
    return tuple(zips)


DEFAULT_ZIP_PATHS: Tuple[Path, ...] = _discover_zip_paths() or (
    DATA_RAW / "HAM10000_images_part_1.zip",
    DATA_RAW / "HAM10000_images_part_2.zip",
)

# 支持直接读取解压后的图像目录（无 zip 时回退使用）
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# --------------------------------------------------------------------------- #
# 图像预处理常量（训练 / 验证 / 推理必须完全一致）
# --------------------------------------------------------------------------- #
IMG_SIZE: int = 224
IMAGENET_MEAN: List[float] = [0.485, 0.456, 0.406]
IMAGENET_STD: List[float] = [0.229, 0.224, 0.225]

# 4 类标签（顺序即 label 索引，与 src/utils.py 保持一致）
TARGET_CLASSES: List[str] = list(CLASS_NAMES)

SPLIT_RATIOS: Dict[str, float] = {"train": 0.70, "val": 0.15, "test": 0.15}


# --------------------------------------------------------------------------- #
# 一、数据划分
# --------------------------------------------------------------------------- #
def prepare_dataset_splits(
    metadata_path: str | os.PathLike = METADATA_CSV,
    output_dir: str | os.PathLike = DATA_PROCESSED,
    test_size: float = SPLIT_RATIOS["test"],
    val_size: float = SPLIT_RATIOS["val"],
    random_state: int = 42,
) -> Dict[str, pd.DataFrame]:
    """筛选 4 类并按 70/15/15 分层抽样，写出 train.csv / val.csv / test.csv。

    分层抽样保证三个子集中 4 个类别的比例与全集一致，避免小类别（bcc 仅占
    约 6%）在某个子集里数量过少导致指标抖动。

    Returns
    -------
    dict
        ``{"train": df_train, "val": df_val, "test": df_test}``。
    """
    metadata_path = Path(metadata_path)
    output_dir = Path(output_dir)

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"未找到元数据文件: {metadata_path}\n"
            f"请确认 HAM10000_metadata.csv 已放入 data/raw/ 目录。"
        )

    df = pd.read_csv(metadata_path)
    required_cols = {"image_id", "dx"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"元数据缺少必要列: {sorted(missing)}，实际列: {list(df.columns)}")

    # 去掉重复 image_id 与缺失标签，避免同一张图同时进入训练集和测试集（数据泄漏）
    df = df.drop_duplicates(subset="image_id").dropna(subset=["image_id", "dx"])

    df_filtered = df[df["dx"].isin(TARGET_CLASSES)].copy()
    if df_filtered.empty:
        raise ValueError(f"筛选 {TARGET_CLASSES} 后没有任何样本，请检查 dx 列取值。")

    print(f"[数据] 原始样本 {len(df)} 条，筛选 4 类后 {len(df_filtered)} 条")
    print("[数据] 各类别数量：")
    for cls in TARGET_CLASSES:
        n = int((df_filtered["dx"] == cls).sum())
        print(f"       {cls:>4s}: {n:5d}  ({n / len(df_filtered) * 100:5.2f}%)")

    output_dir.mkdir(parents=True, exist_ok=True)

    # 第一次切分：留出测试集
    train_val_df, test_df = train_test_split(
        df_filtered,
        test_size=test_size,
        stratify=df_filtered["dx"],
        random_state=random_state,
    )

    # 第二次切分：从 train_val 中再切验证集（相对比例 = val / (1 - test)）
    val_ratio = val_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_ratio,
        stratify=train_val_df["dx"],
        random_state=random_state,
    )

    splits = {"train": train_df, "val": val_df, "test": test_df}
    for name, split_df in splits.items():
        split_df.to_csv(output_dir / f"{name}.csv", index=False)

    # 划分统计（写报告时可直接引用）
    summary = {
        "total_samples": int(len(df_filtered)),
        "random_state": random_state,
        "ratios": {"train": 1.0 - test_size - val_size, "val": val_size, "test": test_size},
        "splits": {
            name: {
                "total": int(len(split_df)),
                "per_class": {
                    cls: int((split_df["dx"] == cls).sum()) for cls in TARGET_CLASSES
                },
            }
            for name, split_df in splits.items()
        },
    }
    with open(output_dir / "split_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[数据] 划分完成，已写入 {output_dir}")
    for name, split_df in splits.items():
        per_class = {c: int((split_df['dx'] == c).sum()) for c in TARGET_CLASSES}
        print(f"       {name:>5s}: {len(split_df):5d} 条  {per_class}")

    return splits


# --------------------------------------------------------------------------- #
# 二、zip 内图像索引与读取
# --------------------------------------------------------------------------- #
_ZIP_HANDLES: Dict[str, zipfile.ZipFile] = {}


def build_image_index(zip_paths: Sequence[str | os.PathLike] | None = None) -> Dict[str, Tuple[str, str]]:
    """建立 ``image_id -> (image_source, member_name)`` 索引。

    ``image_source`` 可以是 zip 文件路径，也可以是解压后的图像目录；
    二者都通过 :func:`read_image` 读取，因此上层代码无需区分。

    Parameters
    ----------
    zip_paths:
        压缩包路径列表；``None`` 时自动发现 ``data/raw/*.zip``。
    """
    paths = tuple(zip_paths) if zip_paths is not None else DEFAULT_ZIP_PATHS

    index: Dict[str, Tuple[str, str]] = {}
    for zip_path in paths:
        zip_path = Path(zip_path)
        if not zip_path.exists():
            print(f"[数据] 警告：未找到图像压缩包 {zip_path}，将跳过。")
            continue
        with zipfile.ZipFile(zip_path) as zf:
            for member in zf.namelist():
                if Path(member).suffix.lower() in IMAGE_EXTENSIONS:
                    index.setdefault(Path(member).stem, (str(zip_path), member))

    # 回退：支持已解压的目录结构 data/raw/**/*.jpg
    if not index and DATA_RAW.is_dir():
        for path in DATA_RAW.rglob("*"):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                index.setdefault(path.stem, (str(path.parent), path.name))

    if not index:
        raise FileNotFoundError(
            f"未能从 {DATA_RAW} 索引到任何图像。请确认该目录下存在 "
            f"HAM10000 图像压缩包（如 HAM10000_images_part_1.zip）或已解压的图像文件夹。"
        )
    return index


def read_image(source: str, member: str) -> Image.Image:
    """从 zip 或普通目录读取一张 RGB 图像。"""
    if Path(source).is_file() and source.lower().endswith(".zip"):
        with _get_zip_handle(source).open(member) as fh:
            return Image.open(fh).convert("RGB")
    return Image.open(Path(source) / member).convert("RGB")


def _get_zip_handle(zip_path: str) -> zipfile.ZipFile:
    """按路径缓存 ZipFile 句柄（多进程 DataLoader 下每个 worker 各有一份）。"""
    zf = _ZIP_HANDLES.get(zip_path)
    if zf is None or getattr(zf, "fp", None) is None:
        zf = zipfile.ZipFile(zip_path)
        _ZIP_HANDLES[zip_path] = zf
    return zf


class SkinLesionDataset(Dataset):
    """HAM10000 4 分类 Dataset，直接从 zip 读取图像。

    Parameters
    ----------
    csv_file:
        包含 ``image_id`` 与 ``dx`` 两列的划分文件。
    zip_paths:
        图像压缩包路径列表。
    transform:
        torchvision 变换。
    image_index:
        可选的预构建索引（多进程场景下避免每个 worker 重复扫描 zip）。
    """

    def __init__(
        self,
        csv_file: str | os.PathLike,
        zip_paths: Sequence[str | os.PathLike] | None = None,
        transform: Optional[transforms.Compose] = None,
        image_index: Optional[Dict[str, Tuple[str, str]]] = None,
    ) -> None:
        self.df = pd.read_csv(csv_file).reset_index(drop=True)
        self.transform = transform
        self.zip_paths = [str(p) for p in (zip_paths if zip_paths is not None else DEFAULT_ZIP_PATHS)]
        self.image_index = image_index if image_index is not None else build_image_index(self.zip_paths)
        self.labels: List[int] = [CLASS_TO_IDX[dx] for dx in self.df["dx"].tolist()]

        # 提前校验：缺失图像应当在上游被发现，而不是训练到一半返回黑图
        missing = [iid for iid in self.df["image_id"].tolist() if iid not in self.image_index]
        if missing:
            raise FileNotFoundError(
                f"{Path(csv_file).name} 中有 {len(missing)} 张图像未找到，"
                f"例如: {missing[:5]}"
            )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        image_id = self.df.at[idx, "image_id"]
        source, member = self.image_index[image_id]
        image = read_image(source, member)

        if self.transform is not None:
            image = self.transform(image)
        return image, self.labels[idx]


# --------------------------------------------------------------------------- #
# 三、数据增强与 DataLoader
# --------------------------------------------------------------------------- #
def get_transforms(
    img_size: int = IMG_SIZE,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """返回 (训练增强, 验证/测试预处理) 两套 transform。

    皮肤镜图像没有固定的「上下」方向，因此除水平翻转外还使用垂直翻转与旋转；
    同时用轻量 ColorJitter 模拟不同设备 / 光照下的成像差异。
    """
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0), ratio=(0.85, 1.15)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    # 验证 / 测试 / 线上推理必须使用同一套确定性预处理
    eval_transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_transform, eval_transform


def compute_class_weights(csv_file: str | os.PathLike) -> Dict[str, float]:
    """按 ``N / (K * n_c)`` 计算类别权重，用于缓解 nv 占比过高的问题。"""
    df = pd.read_csv(csv_file)
    counts = df["dx"].value_counts().to_dict()
    total = len(df)
    num_classes = len(TARGET_CLASSES)
    return {cls: total / (num_classes * counts.get(cls, 1)) for cls in TARGET_CLASSES}


def get_dataloaders(
    processed_dir: str | os.PathLike = DATA_PROCESSED,
    batch_size: int = 32,
    num_workers: int = 0,
    img_size: int = IMG_SIZE,
    weighted_sampling: bool = False,
    pin_memory: Optional[bool] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """构建 train / val / test 三个 DataLoader。

    若 ``data/processed/`` 下还没有划分文件，会自动调用 :func:`prepare_dataset_splits`。
    """
    processed_dir = Path(processed_dir)
    train_csv = processed_dir / "train.csv"
    val_csv = processed_dir / "val.csv"
    test_csv = processed_dir / "test.csv"

    if not (train_csv.exists() and val_csv.exists() and test_csv.exists()):
        print("[数据] 未找到划分文件，自动执行数据划分 ...")
        prepare_dataset_splits(output_dir=processed_dir)

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    train_tf, eval_tf = get_transforms(img_size=img_size)
    image_index = build_image_index()

    train_dataset = SkinLesionDataset(train_csv, transform=train_tf, image_index=image_index)
    val_dataset = SkinLesionDataset(val_csv, transform=eval_tf, image_index=image_index)
    test_dataset = SkinLesionDataset(test_csv, transform=eval_tf, image_index=image_index)

    sampler = None
    shuffle = True
    if weighted_sampling:
        # 可选：过采样小类别（与 class_weight 二选一，避免重复加权）
        class_sample_count = {c: 0 for c in range(len(TARGET_CLASSES))}
        for label in train_dataset.labels:
            class_sample_count[label] += 1
        weights = [1.0 / class_sample_count[label] for label in train_dataset.labels]
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        shuffle = False

    common = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory)
    if num_workers > 0:
        common["persistent_workers"] = True

    train_loader = DataLoader(train_dataset, shuffle=shuffle, sampler=sampler, **common)
    val_loader = DataLoader(val_dataset, shuffle=False, **common)
    test_loader = DataLoader(test_dataset, shuffle=False, **common)
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    prepare_dataset_splits()
    train_loader, val_loader, test_loader = get_dataloaders(batch_size=32, num_workers=0)
    print(
        f"[数据] DataLoader 构建成功：train={len(train_loader)} / "
        f"val={len(val_loader)} / test={len(test_loader)} 个 batch"
    )
    images, labels = next(iter(train_loader))
    print(f"[数据] 一个 batch 的 shape: images={tuple(images.shape)}, labels={tuple(labels.shape)}")
    print(f"[数据] 训练集类别权重: {compute_class_weights(DATA_PROCESSED / 'train.csv')}")
