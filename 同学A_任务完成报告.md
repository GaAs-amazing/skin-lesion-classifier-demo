# 项目完成情况总览

> 对应分工文档：`TEAM_WORK_DIVISION.md` 与课程要求 `人工智能导论大作业_自主选题说明.md`
> 更新日期：2026-12-16

## 一、结论速览

整个项目**已经全部跑通并产出真实结果**：三个模型训练完成、测试集评估完成、
Gradio 演示系统可运行、项目报告 PDF 与演示视频脚本已写好。

| 交付物 | 状态 | 位置 |
| --- | --- | --- |
| 数据划分与流水线 | ✅ | `src/dataset.py` → `data/processed/` |
| 三个模型结构 | ✅ | `src/models/` |
| 训练脚本 | ✅ | `train.py` |
| 评估脚本 + 混淆矩阵 | ✅ | `evaluate.py` → `outputs/` |
| 三个模型权重 | ✅ 已训练 | `checkpoints/*.pth` |
| 前端界面 | ✅ 已联调 | `app.py` |
| 项目报告 PDF（7 页） | ✅ | `项目报告.pdf` |
| 演示视频脚本 | ✅ | `演示视频脚本.md` |
| 数据质量自检工具 | ✅ | `verify_dataset.py` |

## 二、本次实验结果

测试集 1415 张（与训练/验证严格分层、无重叠）：

| 模型 | Accuracy | Macro-F1 | 恶性病变召回率 | 参数量 | 单张推理 |
| --- | --- | --- | --- | --- | --- |
| 自建CNN (Baseline) | 0.6269 | 0.5067 | 0.7172 | 1.21 M | 1.76 ms |
| ResNet18 (迁移学习) | 0.8481 | 0.7758 | 0.8279 | 11.18 M | 3.77 ms |
| MobileNetV2 (轻量化) | 0.8502 | 0.7736 | 0.7746 | 2.23 M | 6.57 ms |

结论：迁移学习显著优于从零训练；MobileNetV2 用 1/5 参数量达到和 ResNet18 相当的准确率。

## 三、数据问题（已解决，值得写进报告）

训练初期三个模型全部退化成「只预测 nv」，验证准确率恰好等于 nv 占比。
排查确认**不是代码问题**，而是早期 `HAM10000_metadata.csv` 的标签与官方元数据
约有一半不一致（本地 nv=7031，官方 nv=6705）。图像字节本身与官方数据一致
（MD5 比对相同）。

换成官方元数据后，标签排列检验由 z=+1.66（不显著）变为 **z=+18.79**（极显著），
同样的代码立刻正常学习。这段排查过程已写入报告第 3 章，是很加分的可靠性分析。

同时保留了 `verify_dataset.py`，换数据后可一键复检。

## 四、如何复现

```bash
# 环境：Python 3.13 + .venv（已装 CUDA 版 torch 2.9.1 / gradio 6.33）
# 在项目根目录执行：
python src/dataset.py            # 分层划分 70/15/15
python verify_dataset.py         # 数据自检（应显示「通过」）
python train.py --model all      # 训练三个模型（GPU 约 88 分钟）
python evaluate.py --model all   # 评估并生成全部图表
python app.py                    # 启动 Web 演示
```

## 五、交付物清单（给同学 B / 提交用）

| 文件 | 用途 |
| --- | --- |
| `项目报告.pdf` | 7 页报告（正文 5 页 + 附录 2 页） |
| `演示视频脚本.md` | 3–5 分钟视频分镜与录制清单 |
| `outputs/metrics_summary.csv` | 三模型指标对比表（报告表 1 来源） |
| `outputs/confusion_matrix_*.png` | 混淆矩阵（含归一化版） |
| `outputs/model_comparison.png` | 准确率/F1/参数量柱状图 |
| `outputs/training_curves.png` | 训练过程曲线 |
| `outputs/predictions_*.csv` | 逐样本预测，用于失败案例分析 |
| `outputs/error_cases/` | 高置信度判错案例图 |
| `outputs/dataset_check.json` | 数据质量自检报告 |

## 六、注意事项

1. 报告中的数字全部来自 `outputs/metrics_summary.json` 的真实输出，没有写死。
2. 模型权重（`checkpoints/*.pth`）和数据集（`data/raw/`）不进入 Git（已 ignore），
   需按 README 说明本地放置或重新训练。
3. 演示视频还需录制：脚本已写好，按 `演示视频脚本.md` 操作即可。
4. AI 使用说明已写入报告附录，请组员核对自己实际的工作描述与贡献比例
   （当前写的是 A 55% / B 45%，请按实际情况调整）。
