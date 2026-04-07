import torch
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from utils.dataset import WellLogDataset
from utils.visualization import plot_logging_profile, plot_attention_heatmap
from models.transformer import WellLogTransformer
from utils.metrics import calculate_sequence_metrics

def evaluate():
    WINDOW_SIZE = 64
    BATCH_SIZE = 128
    NUM_CLASSES = 12
    FEATURES = ['GR', 'SP', 'DTC', 'RHOB', 'NPHI']
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        # 仅加载测试集数据
        test_x = np.load('data/processed/test_x.npy')
        test_y = np.load('data/processed/test_y.npy')
    except Exception as e:
        print("Processed data not found. Please run 'python utils/preprocess.py' first.")
        return

    # 为了画图明显，取其中连续的一段
    test_len = 2000
    test_dataset = WellLogDataset(test_x[:test_len], test_y[:test_len], window_size=WINDOW_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = WellLogTransformer(input_dim=len(FEATURES), num_classes=NUM_CLASSES).to(DEVICE)
    try:
        model.load_state_dict(torch.load("models/transformer_weights.pth", map_location=DEVICE))
    except FileNotFoundError:
        print("Warning: Pre-trained weights not found. Using randomly initialized weights.")
    
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            outputs = model(batch_x)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(batch_y.cpu().numpy())
            
    metrics = calculate_sequence_metrics(all_targets, all_preds)
    print(f"Evaluation Acc: {metrics['Accuracy']:.4f}, F1: {metrics['Macro-F1']:.4f}")

    # ==========================
    print("Generating visualizations...")
    # CV任务示例：预测结果叠加原始图像 (将测井曲线及真实/预测岩性可视化)
    # 取前200个测试截段的结果 (仅画 GR 曲线作为背景)
    demo_samples = 200
    depths = np.arange(demo_samples)
    plot_logging_profile(
        depths, 
        original_curve=test_x[:demo_samples, 0], # 特征的第0列即是标准化后的 GR
        true_labels=all_targets[:demo_samples],
        pred_labels=all_preds[:demo_samples]
    )

    # NLP任务示例：Attention权重热力图
    # 为方便实现示例，生成模拟注意力矩阵 (实际应从模型中抽取Transformer在某层的attention_weights)
    attention_weights_mock = np.random.rand(WINDOW_SIZE, WINDOW_SIZE)
    seq_tokens = [f"t_{i}" for i in range(WINDOW_SIZE)]
    plot_attention_heatmap(attention_weights_mock, seq_tokens)

    print("Vis completed: Check 'profile_overlay.png' and 'attention_heatmap.png'.")

if __name__ == "__main__":
    evaluate()
