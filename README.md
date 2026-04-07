# 测井岩性识别深度学习项目

本项目用于基于测井曲线进行岩性识别预测。
数据集参考：https://github.com/bolgebrygg/Force-2020-Machine-Learning-competition

## 目录结构

- `data/`：存放原始数据(`raw/`)与预处理数据(`processed/`)
- `models/`：
  - `baseline.py`：随机森林分类器基准模型
  - `transformer.py`：基于Transformer的序列预测改进模型
- `utils/`：辅助脚本（数据加载、指标计算、可视化图表生成等）
- `train.py`：训练入口脚本，其中包含了对比实验(Baseline vs 改进模型)的评估结果输出
- `evaluate.py`：模型评估及其可视化执行脚本
- `requirements.txt`：运行环境依赖

## 评估指标说明

本项目选用了 **准确率 (Accuracy)** 和 **宏平均F1分数 (Macro-F1)**。

- 选择理由：由于地层岩性存在比例失衡（例如泥岩占绝大多数，碳酸盐岩很少）。若是单纯依赖Accuracy，被误判的少数类会淹没在基数庞大的多数类中难以察觉，因此通过Macro-F1独立看待每一类别的效果。
- 更多详见`utils/metrics.py`说明。

## 可视化内容

- **CV任务风格的预测图 (剖面叠加)**：执行`evaluate.py`后将生成 `profile_overlay.png`。该图模拟了计算机视觉中实例分割(断层检测)覆盖图的做法，我们将预测测井相作为背景颜色直接填涂在原始曲线后边，使得错误与正确一目了然。
- **NLP任务风格的Attention图**：执行`evaluate.py`后将生成 `attention_heatmap.png`。直观显示了模型在长度为window_size的时间窗内提取前后测井关联特征时的“关注点”。

## 运行方法

1. 配置环境：`pip install -r requirements.txt`
2. 执行训练(包含基线对比)：`python train.py`
3. 执行评估与可视化图表生成：`python evaluate.py`
