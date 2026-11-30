"""
Gradio 交互前端主入口
"""

import gradio as gr
from src.predict import predict_pipeline

def run_app():
    title = "🩺 基于深度学习的皮肤病变辅助分类系统"
    description = (
        "本系统为《人工智能导论》课程大作业演示系统，基于 HAM10000 皮肤镜图像进行多模型对比。"
        "支持上传皮肤镜特写图片，自动输出 4 类病变置信度与科普提示。"
    )
    article = (
        "### ⚠️ 医疗伦理与免责声明\n"
        "1. 本系统仅作为深度学习图像分类课程演示与学术探讨，**非临床诊断医疗工具**。\n"
        "2. 系统仅针对皮肤镜特写图片进行训练，日常手机拍摄、光照不均或模糊图像可能导致严重误诊。\n"
        "3. 任何医疗决策均须以医院执业皮肤科医生的面诊与病理活检为准。"
    )

    with gr.Blocks(title=title) as demo:
        gr.Markdown(f"# {title}")
        gr.Markdown(description)

        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(type="pil", label="上传皮肤镜特写图像 (jpg/png)")
                model_selector = gr.Dropdown(
                    choices=["自建CNN (Baseline)", "ResNet18 (迁移学习)", "MobileNetV2 (轻量化)"],
                    value="ResNet18 (迁移学习)",
                    label="选择推理模型"
                )
                submit_btn = gr.Button("开始辅助识别", variant="primary")
                clear_btn = gr.Button("清空输入")

            with gr.Column(scale=1):
                output_label = gr.Label(num_top_classes=4, label="预测类别与置信度分布")
                output_text = gr.Markdown(label="病理科普与建议")

        gr.Markdown(article)

        submit_btn.click(
            fn=predict_pipeline,
            inputs=[input_image, model_selector],
            outputs=[output_label, output_text]
        )
        clear_btn.click(
            fn=lambda: (None, {}, ""),
            inputs=None,
            outputs=[input_image, output_label, output_text]
        )

    demo.launch(inbrowser=True)

if __name__ == "__main__":
    run_app()
