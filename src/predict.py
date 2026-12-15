"""
前后端推理接口（同学 A 交付给同学 B 的衔接产物）

对外只暴露一个函数 :func:`predict_pipeline`，签名与返回值保持稳定，
Gradio 前端（app.py）不需要了解模型内部实现：

    >>> confidences, detail_text, extra = predict_pipeline(pil_image, "ResNet18 (迁移学习)")

* ``confidences``: ``{ "色素痣 (nv)": 0.93, ... }``，可直接喂给 ``gr.Label``；
* ``detail_text``: 面向用户的 Markdown 科普说明；
* ``extra``: 附加信息（推理耗时、参数量、是否为真实权重），便于前端展示。

设计要点
--------
* 模型按 ``model_name`` 缓存，避免每次点击都重新加载权重。
* 权重缺失或损坏时**明确报错**，绝不返回伪造的置信度（课程要求"不得以预先写死的
  结果替代模型输出"）。
* 预处理与 ``src/dataset.py`` 中验证/测试阶段的 transform 完全一致。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
from PIL import Image

from src.dataset import IMG_SIZE, get_transforms
from src.models import MODEL_REGISTRY, get_checkpoint_name, get_display_name, get_model, resolve_model_name
from src.utils import CLASS_INFO, CLASS_NAMES

CHECKPOINT_DIR: Path = Path(__file__).resolve().parent.parent / "checkpoints"

# 推理预处理：与训练时的验证/测试 transform 保持严格一致
_, inference_transform = get_transforms(img_size=IMG_SIZE)

# 已加载模型缓存：key 为规范模型名
_MODEL_CACHE: Dict[str, torch.nn.Module] = {}


def _get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_inference_model(
    model_name: str,
    checkpoint_dir: str | Path = CHECKPOINT_DIR,
) -> torch.nn.Module:
    """加载（并缓存）指定模型的权重。

    Raises
    ------
    FileNotFoundError
        权重文件不存在时抛出，提示用户先运行 train.py。
    """
    key = resolve_model_name(model_name)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    device = _get_device()
    ckpt_path = Path(checkpoint_dir) / get_checkpoint_name(key)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"未找到 {key} 的权重文件: {ckpt_path}\n"
            f"请先在项目根目录运行: python train.py --model {key}"
        )

    model = get_model(key, num_classes=len(CLASS_NAMES), pretrained=False)
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)

    if isinstance(payload, dict) and "state_dict" in payload:
        state_dict = payload["state_dict"]
        saved_classes = payload.get("class_names")
        if saved_classes and list(saved_classes) != list(CLASS_NAMES):
            raise ValueError(
                f"权重 {ckpt_path.name} 的类别顺序 {saved_classes} 与代码中的 {CLASS_NAMES} 不一致。"
            )
    else:
        state_dict = payload

    model.load_state_dict(state_dict)
    model.to(device).eval()
    _MODEL_CACHE[key] = model
    return model


def clear_model_cache() -> None:
    """清空模型缓存（重新训练权重后调用）。"""
    _MODEL_CACHE.clear()


def predict_pipeline(
    image: Optional[Image.Image],
    model_name: str = "ResNet18 (迁移学习)",
    checkpoint_dir: str | Path = CHECKPOINT_DIR,
) -> Tuple[Optional[Dict[str, float]], str]:
    """对单张 PIL 图像做前向推理（与 app.py 约定的两返回值接口）。

    Returns
    -------
    (confidences, detail_text)
        ``confidences`` 为 ``{类别展示名: 概率}``，可直接喂给 ``gr.Label``；
        出错时第一项为 ``None``，第二项为错误说明。推理耗时已写入 ``detail_text``。
    """
    confidences, detail_text, _ = predict_with_meta(
        image, model_name=model_name, checkpoint_dir=checkpoint_dir
    )
    return confidences, detail_text


def predict_with_meta(
    image: Optional[Image.Image],
    model_name: str = "ResNet18 (迁移学习)",
    checkpoint_dir: str | Path = CHECKPOINT_DIR,
) -> Tuple[Optional[Dict[str, float]], str, str]:
    """与 :func:`predict_pipeline` 相同，但额外返回一行运行时信息。

    Returns
    -------
    (confidences, detail_text, extra_text)
    """
    if image is None:
        return None, "### 请先上传一张皮肤镜图片\n支持 jpg / png 格式的皮肤病变特写照片。", ""

    if not isinstance(image, Image.Image):
        return None, "### 输入格式错误\n请上传图像文件（jpg/png）。", ""

    try:
        key = resolve_model_name(model_name)
        model = load_inference_model(key, checkpoint_dir=checkpoint_dir)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        return (
            None,
            f"### ⚠️ 模型暂不可用\n```\n{exc}\n```\n"
            f"请先训练模型：`python train.py --model {model_name}`",
            "",
        )

    device = _get_device()
    if image.mode != "RGB":
        image = image.convert("RGB")

    tensor = inference_transform(image).unsqueeze(0).to(device)

    start = time.perf_counter()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().tolist()
    if device.type == "cuda":
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - start) * 1000.0

    confidences = {
        f"{CLASS_INFO[cls]['name_cn']} ({cls})": round(float(p), 4)
        for cls, p in zip(CLASS_NAMES, probs)
    }

    top_idx = int(max(range(len(probs)), key=probs.__getitem__))
    top_class = CLASS_NAMES[top_idx]
    info = CLASS_INFO[top_class]

    # 置信度分层提示：低置信度时提醒用户结果不可靠
    if probs[top_idx] >= 0.80:
        confidence_hint = "模型对该判断较为确信。"
    elif probs[top_idx] >= 0.55:
        confidence_hint = "模型置信度中等，建议结合其他检查综合判断。"
    else:
        confidence_hint = "⚠️ 模型置信度较低，各分类概率接近，该结果参考价值有限。"

    detail_text = (
        f"### 识别结果：{info['name_cn']}（{top_class}）\n\n"
        f"| 项目 | 内容 |\n"
        f"| --- | --- |\n"
        f"| 预测类别 | **{info['name_cn']} ({top_class})** |\n"
        f"| 置信度 | **{probs[top_idx] * 100:.2f}%** |\n"
        f"| 病变属性 | {info['type']} |\n"
        f"| 推理模型 | {get_display_name(key)} |\n\n"
        f"**医学科普**：{info['description']}\n\n"
        f"> {confidence_hint}\n>\n"
        f"> ⚠️ **免责声明**：本系统为《人工智能导论》课程教学演示，"
        f"基于公开数据集 HAM10000 训练，**不具备临床诊断效力**，"
        f"切勿用于自我诊断或替代专业医师面诊。"
    )

    extra_text = (
        f"推理耗时 `{latency_ms:.1f} ms` · 设备 `{device.type}` · "
        f"权重 `{get_checkpoint_name(key)}`"
    )
    return confidences, detail_text, extra_text


def available_models() -> list[str]:
    """返回前端下拉框可用的模型展示名列表。"""
    return [meta["display_name"] for meta in MODEL_REGISTRY.values()]


def model_status(model_name: str, checkpoint_dir: str | Path = CHECKPOINT_DIR) -> str:
    """返回权重文件状态说明，供前端显示「已就绪 / 未训练」。"""
    key = resolve_model_name(model_name)
    ckpt = Path(checkpoint_dir) / get_checkpoint_name(key)
    if ckpt.exists():
        size_mb = ckpt.stat().st_size / 1e6
        return f"✅ 权重已就绪（{ckpt.name}, {size_mb:.1f} MB）"
    return f"⚠️ 尚未训练（缺少 {ckpt.name}）"


if __name__ == "__main__":
    # 手动自测入口：从测试集里取一张图跑一遍推理
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    from src.dataset import DATA_PROCESSED, build_image_index, read_image

    if not (DATA_PROCESSED / "test.csv").exists():
        print("请先运行 python src/dataset.py 生成划分文件。")
        raise SystemExit(0)

    import pandas as pd

    row = pd.read_csv(DATA_PROCESSED / "test.csv").iloc[0]
    source, member = build_image_index()[row["image_id"]]
    img = read_image(source, member)

    print(f"测试图像: {row['image_id']}  真实类别: {row['dx']}")
    for name in available_models():
        print(f"\n--- {name} ---")
        print(model_status(name))
        try:
            conf, detail, extra = predict_with_meta(img, name)
            print(conf)
            print(detail)
            print(extra)
        except FileNotFoundError as exc:
            print(exc)
