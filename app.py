"""
Gradio 交互前端主入口

《人工智能导论》课程大作业：基于深度学习的皮肤病变辅助分类演示系统

功能
----
* 上传皮肤镜图像，选择三个模型之一（自建CNN / ResNet18 / MobileNetV2）进行推理；
* 展示四类病变的置信度分布、病理科普、低置信度提醒与免责声明；
* 查看三个模型在测试集上的指标对比（读取 outputs/ 下的真实评估结果）；
* 提供示例图片一键测试；
* 页面顶部显示各模型权重是否已就绪（缺权重时明确提示，不伪造结果）。
"""

from __future__ import annotations

import json
from pathlib import Path

import gradio as gr
import pandas as pd

from src.models import MODEL_REGISTRY
from src.predict import available_models, model_status, predict_pipeline

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
METRICS_CSV = OUTPUT_DIR / "metrics_summary.csv"


def _load_metrics_markdown() -> str:
    """把 evaluate.py 产出的真实指标表格转成 Markdown。"""
    if not METRICS_CSV.exists():
        return "> 尚未评估。请先在项目根目录运行：`python evaluate.py --model all`"
    df = pd.read_csv(METRICS_CSV)
    keep = [
        c
        for c in ["display_name", "accuracy", "macro_f1", "weighted_f1", "latency_median_ms", "params_millions"]
        if c in df.columns
    ]
    rename = {
        "display_name": "模型",
        "accuracy": "Accuracy",
        "macro_f1": "Macro-F1",
        "weighted_f1": "Weighted-F1",
        "latency_median_ms": "推理耗时(ms)",
        "params_millions": "参数量(M)",
    }
    table = df[keep].rename(columns=rename)
    for c in table.columns[1:]:
        table[c] = table[c].map(lambda v: f"{v:.4f}" if abs(v) < 100 else f"{v:.1f}")
    lines = ["| " + " | ".join(table.columns) + " |", "| " + " | ".join(["---"] * len(table.columns)) + " |"]
    for _, row in table.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row.tolist()) + " |")
    return "\n".join(lines)


def _model_status_markdown() -> str:
    lines = []
    for meta in MODEL_REGISTRY.values():
        lines.append(f"- **{meta['display_name']}**：{model_status(meta['display_name'])}")
    return "\n".join(lines)


def run_app() -> None:
    title = "🩺 基于深度学习的皮肤病变辅助分类系统"
    description = (
        "本系统为《人工智能导论》课程大作业演示系统，基于 HAM10000 皮肤镜图像进行多模型对比。"
        "支持上传皮肤镜图片，自动输出 4 类病变的置信度分布与科普提示。"
    )
    article = (
        "### ⚠️ 医疗伦理与免责声明\n"
        "1. 本系统仅作为深度学习图像分类课程演示与学术探讨，**非临床诊断医疗工具**。\n"
        "2. 系统仅针对皮肤镜图像训练，日常手机拍摄、光照不均或模糊图像可能导致误判。\n"
        "3. 任何医疗决策均须以医院执业皮肤科医生的面诊与病理活检为准。"
    )

    examples = []
    for cls in ["nv", "mel", "bkl", "bcc"]:
        p = PROJECT_ROOT / "assets" / f"example_{cls}.jpg"
        if p.exists():
            examples.append([str(p), "ResNet18 (迁移学习)"])

    with gr.Blocks(title=title) as demo:
        gr.Markdown(f"# {title}")
        gr.Markdown(description)

        with gr.Accordion("📊 模型状态与测试集指标（真实评估结果）", open=False):
            gr.Markdown("**权重状态**")
            status_box = gr.Markdown(_model_status_markdown())
            gr.Markdown("**测试集指标对比**")
            metrics_box = gr.Markdown(_load_metrics_markdown())

        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(type="pil", label="上传皮肤镜图像 (jpg/png)")
                model_selector = gr.Dropdown(
                    choices=available_models(),
                    value="ResNet18 (迁移学习)",
                    label="选择推理模型",
                )
                with gr.Row():
                    submit_btn = gr.Button("开始辅助识别", variant="primary")
                    clear_btn = gr.Button("清空输入")
                refresh_btn = gr.Button("刷新模型状态与指标", size="sm")
                extra_label = gr.Markdown("")

            with gr.Column(scale=1):
                output_label = gr.Label(num_top_classes=4, label="预测类别与置信度分布")
                output_text = gr.Markdown(label="病理科普与建议")

        if examples:
            gr.Examples(examples=examples, inputs=[input_image, model_selector], label="示例图像（来自测试集）")

        gr.Markdown(article)

        submit_btn.click(
            fn=predict_pipeline,
            inputs=[input_image, model_selector],
            outputs=[output_label, output_text],
        )
        clear_btn.click(
            fn=lambda: (None, {}, ""),
            inputs=None,
            outputs=[input_image, output_label, output_text],
        )
        refresh_btn.click(
            fn=lambda: (_model_status_markdown(), _load_metrics_markdown()),
            inputs=None,
            outputs=[status_box, metrics_box],
        )

    demo.launch(inbrowser=True, theme=gr.themes.Soft())


if __name__ == "__main__":
    run_app()
