"""
前后端推理接口封装：
负责接收一张输入图像与模型名称，完成尺寸变换、归一化、前向推理，
并返回各个类别的置信度字典及对应的科普说明。
"""

import os
from typing import Dict, Tuple, Any
from PIL import Image
import torch
import torchvision.transforms as transforms

from src.utils import CLASS_NAMES, CLASS_INFO, IDX_TO_CLASS

# 标准推理预处理 Pipeline (与训练/验证保持严格一致)
inference_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def predict_pipeline(
    image: Image.Image,
    model_name: str = "ResNet18",
    checkpoint_dir: str = "checkpoints"
) -> Tuple[Dict[str, float], str]:
    """
    对传入的 PIL 图像进行单张推理。
    
    参数:
        image: PIL.Image 格式的输入图像
        model_name: "自建CNN", "ResNet18", "MobileNetV2" 之一
        checkpoint_dir: 权重保存目录
        
    返回:
        (confidences_dict, info_text): 类别置信度字典 与 详细科普说明文本
    """
    if image is None:
        return {}, "请先上传一张皮肤镜图片。"

    # 保证图像为 RGB 格式
    if image.mode != "RGB":
        image = image.convert("RGB")

    # 预处理输入图像
    input_tensor = inference_transform(image).unsqueeze(0)  # [1, 3, 224, 224]

    # TODO: 当模型权重就绪时，加载相应模型进行真实前向传播。
    # 这里设置示例返回值，保证前端即使在未训练模型时也可跑通界面骨架。
    # 真实逻辑示例：
    # model = load_model(model_name)
    # with torch.no_grad():
    #     outputs = model(input_tensor)
    #     probs = torch.softmax(outputs, dim=1)[0].tolist()
    
    # 占位置信度（仅供前后端联调测试）
    dummy_probs = [0.15, 0.70, 0.10, 0.05]
    confidences = {
        f"{CLASS_INFO[cls]['name_cn']} ({cls})": round(prob, 4)
        for cls, prob in zip(CLASS_NAMES, dummy_probs)
    }

    # 获取最高置信度类别
    top_class = "mel"
    info = CLASS_INFO[top_class]
    detail_text = (
        f"### 诊断提示：【{info['name_cn']}（{top_class}）】\n"
        f"- **病变属性**：{info['type']}\n"
        f"- **医学科普**：{info['description']}\n\n"
        f"> ⚠️ **免责提示**：该系统为课程教学实验模型，结果仅供参考，切勿用于自我诊断或替代专业医师看诊！"
    )

    return confidences, detail_text
