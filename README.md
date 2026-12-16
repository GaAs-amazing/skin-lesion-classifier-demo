# 基于深度学习的皮肤病变辅助分类演示系统

> 《人工智能导论》课程大作业 / 深度学习综合实训项目  
> 🌐 **在线演示：<https://gaas-amazing.github.io/skin-lesion-classifier-demo/>**（浏览器本地推理，无需安装）  
> ⚠️ **免责声明：本项目仅用于课程实验教学与算法演示，不具备临床诊断效力，不可作为医疗诊断依据。**

---

## 🌐 在线网页版（GitHub Pages）

仓库的 `docs/` 目录是一个**纯静态网页**，已通过 GitHub Pages 发布为公开站点：

**<https://gaas-amazing.github.io/skin-lesion-classifier-demo/>**

任何人都能直接打开，无需安装 Python 或下载项目：

- 三个模型导出为 ONNX（`docs/models/*.onnx`），用 `onnxruntime-web` 在**浏览器本地**完成真实推理；
- 图片不会上传到服务器，纯前端静态托管；
- 页面包含：上传/示例图、模型切换、四类置信度、科普与免责声明、真实测试集指标表、混淆矩阵与训练曲线。

复现发布：仓库 Settings → Pages → Source 选择 `main` 分支 `/docs` 目录即可。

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
├── verify_dataset.py       # 数据完整性自检（标签排列检验）
├── make_synthetic_dataset.py # 生成合成数据，用于验证代码链路
├── app.py                  # Gradio Web 前端启动脚本
├── report.html / 项目报告.pdf  # 项目报告
└── 演示视频脚本.md          # 3–5 分钟演示视频分镜脚本
```

---

## 🚀 快速上手

### 0. 环境说明

本项目开发环境为 Python 3.13：
- PyTorch 2.9.1（CUDA 12.8 版，可自动回退到 CPU）；
- torchvision 0.24.1、gradio 6.x、scikit-learn、pandas、matplotlib、seaborn。

本机有 NVIDIA RTX 5060 Laptop GPU，训练时 `train.py` 会自动选择 `cuda`；
无 GPU 的机器上会回退到 CPU（速度慢很多，但命令不变）。

### 1. 环境安装
建议使用虚拟环境（如 conda 或 venv）：
```bash
# 安装基础依赖
pip install -r requirements.txt
```

### 2. 数据准备
把 HAM10000 的**图像压缩包**与**元数据**放到 `data/raw/` 下：

```text
data/raw/
├── HAM10000_metadata.csv          # 必须包含 image_id, dx 两列
├── HAM10000_images_part_1.zip     # 约 5000 张
└── HAM10000_images_part_2.zip     # 约 5015 张
```

无需解压。数据目录也可以用环境变量覆盖（便于把大文件放到其他磁盘）：
`SKIN_DATA_RAW` / `SKIN_DATA_PROCESSED`。

> ⚠️ **上传数据前请先跑一次完整性自检**：
> ```bash
> python verify_dataset.py
> ```
> 该脚本会做「标签排列检验」，确认图像内容与标签之间确实存在可学习的关联。
> 如果它报告 ❌，说明这份图像/标签配对有问题，训练只会退化成「全预测 nv」，
> **必须先换数据**，调模型超参没有意义。

### 3. 一键跑完数据 → 训练 → 评估

```bash
# ① 划分数据（70/15/15 分层抽样，重复运行会覆盖）
python src/dataset.py

# ② 训练三个模型（或 --model ResNet18 只训一个）
python train.py --model all

# ③ 在测试集上评估 + 出混淆矩阵 / 对比表 / 训练曲线
python evaluate.py --model all
```

产物位置：

| 路径 | 内容 |
| --- | --- |
| `data/processed/{train,val,test}.csv` | 分层抽样后的划分文件 |
| `data/processed/split_summary.json` | 各子集类别分布统计（写报告可直接引用） |
| `checkpoints/{custom_cnn,resnet18,mobilenet_v2}.pth` | 三个模型的权重（带元数据） |
| `outputs/metrics_summary.csv` | 三模型测试集指标对比表 |
| `outputs/metrics_summary.json` | 完整指标（含每类 P/R/F1、推理耗时） |
| `outputs/confusion_matrix_*.png` | 每个模型的混淆矩阵（含按行归一化版） |
| `outputs/model_comparison.png` | 准确率 / Macro-F1 / 参数量柱状图 |
| `outputs/training_curves.png` | 三模型训练过程曲线 |
| `outputs/predictions_*.csv` | 逐样本预测结果（用于分析失败案例） |
| `outputs/error_cases/` | 高置信度判错的典型失败案例图 |

### 4. 启动 Web 演示界面
当权重文件放置于 `checkpoints/` 目录下后，直接执行：
```bash
python app.py
```
终端会输出本地访问链接（通常为 `http://127.0.0.1:7860`），在浏览器打开即可体验。

---

## 📈 本次实验结果（已在本机复现）

三模型在同一 70/15/15 划分上训练，测试集 1415 张：

| 模型 | Accuracy | Macro-F1 | 恶性病变召回率 | 参数量 | 单张推理 |
| --- | --- | --- | --- | --- | --- |
| 自建CNN (Baseline) | 0.6269 | 0.5067 | 0.7172 | 1.21 M | 1.76 ms |
| ResNet18 (迁移学习) | 0.8481 | 0.7758 | 0.8279 | 11.18 M | 3.77 ms |
| MobileNetV2 (轻量化) | 0.8502 | 0.7736 | 0.7746 | 2.23 M | 6.57 ms |

完整指标、混淆矩阵、训练曲线与失败案例均在 `outputs/` 下，由 `evaluate.py` 自动生成。

---

## 🧪 链路自检（合成数据）

如果暂时没有可用的真实数据，可以用合成数据验证整条代码链路是否正常：

```bash
python make_synthetic_dataset.py      # 生成类别可分的合成图像
SKIN_DATA_RAW=data/synthetic_raw \
SKIN_DATA_PROCESSED=data/synthetic_processed \
python train.py --model all

SKIN_DATA_PROCESSED=data/synthetic_processed python evaluate.py --model all
```

> 合成数据**只用于验证代码**，结果不能写进报告。真实实验必须使用 HAM10000。
