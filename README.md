# 基于深度学习的皮肤病变辅助分类演示系统

> 《人工智能导论》课程大作业 / 深度学习综合实训项目  
> ⚠️ **免责声明：本项目仅用于课程实验教学与算法演示，不具备临床诊断效力，不可作为医疗诊断依据。**

---

## 📌 项目简介
本项目基于公开的 **HAM10000** 皮肤镜图像数据集，聚焦于 4 类常见皮肤病变（色素痣 `nv`、黑色素瘤 `mel`、基底细胞癌 `bcc`、良性角化病变 `bkl`），设计并实现了包含**自建基线 CNN、ResNet18 迁移学习、MobileNetV2 轻量化网络**的横向对比实验。系统通过 **Gradio** 搭建了轻量化 Web 交互前端，提供图像上传、多模型实时推理、置信度柱状图可视化及科普说明。

---

## 🛠️ 项目目录结构
```text
skin-lesion-classifier/
├── .gitignore              # Git 忽略配置（已忽略大图与模型权重）
├── requirements.txt        # 项目 Python 依赖列表
├── README.md               # 项目使用说明
│
├── data/                   # 数据存放目录（本地使用，不提交 Git）
│   ├── raw/                # 原始 HAM10000 图片及 HAM10000_metadata.csv
│   └── processed/          # 过滤整理后的 4 类 train.csv, val.csv, test.csv
│
├── checkpoints/            # 存放训练好的模型权重文件 (.pth)
│
├── src/                    # 核心源代码
│   ├── __init__.py
│   ├── dataset.py          # 数据集读取与增强 Pipeline
│   ├── models/             # 模型网络结构定义
│   │   ├── __init__.py
│   │   ├── custom_cnn.py   # 自建基线 CNN
│   │   ├── resnet.py       # ResNet18
│   │   └── mobilenet.py    # MobileNetV2
│   ├── utils.py            # 工具函数（标签映射、科普文本、早停机制等）
│   └── predict.py          # 前后端连接桥梁：推理接口函数
│
├── train.py                # 模型训练主脚本
├── evaluate.py             # 测试集评估与混淆矩阵绘制脚本
└── app.py                  # Gradio Web 前端启动脚本
```

---

## 🚀 快速上手

### 1. 环境安装
建议使用虚拟环境（如 conda 或 venv）：
```bash
# 安装基础依赖
pip install -r requirements.txt
```

### 2. 启动 Web 演示界面
当权重文件放置于 `checkpoints/` 目录下后，直接执行：
```bash
python app.py
```
终端会输出本地访问链接（通常为 `http://127.0.0.1:7860`），在浏览器打开即可体验。
