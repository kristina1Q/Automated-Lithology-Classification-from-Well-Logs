import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd

from utils.dataset import WellLogDataset
from utils.metrics import calculate_sequence_metrics
from models.transformer import WellLogTransformer
from models.baseline import BaselineModel

# Focal Loss 解决样本不平衡
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.alpha = torch.tensor(alpha) if alpha is not None else None

    def forward(self, inputs, targets):
        ce_loss = nn.CrossEntropyLoss(weight=self.alpha, reduction='none')(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        return focal_loss.sum()

def main():
    # 超参数配置
    WINDOW_SIZE = 64
    BATCH_SIZE = 128
    EPOCHS = 10
    LR = 1e-4
    NUM_CLASSES = 12
    FEATURES = ['GR', 'SP', 'DTC', 'RHOB', 'NPHI']
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {DEVICE}")
    print("Loading processed force2020 dataset from .npy files...")
    
    try:
        train_x = np.load('data/processed/train_x.npy')
        train_y = np.load('data/processed/train_y.npy')
        test_x = np.load('data/processed/test_x.npy')
        test_y = np.load('data/processed/test_y.npy')
    except Exception as e:
        print("Processed data not found. Please run 'python utils/preprocess.py' first.")
        print(f"Error: {e}")
        return

    # 为了避免运行时间过长（百万条数据），出于教学展示截取一部分数据用于测试验证，可自行去除切片：
    demo_len = 10000
    train_dataset = WellLogDataset(train_x[:demo_len], train_y[:demo_len], window_size=WINDOW_SIZE)
    test_dataset = WellLogDataset(test_x[:2000], test_y[:2000], window_size=WINDOW_SIZE)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 1. 训练基线模型并评估 (对比实验)
    print("\n--- Training Baseline (Random Forest) ---")
    baseline = BaselineModel()
    baseline.train(train_loader)
    base_preds, base_targets = baseline.predict(test_loader)
    base_metrics = calculate_sequence_metrics(base_targets, base_preds)
    print(f"Baseline Results - Acc: {base_metrics['Accuracy']:.4f}, F1: {base_metrics['Macro-F1']:.4f}")

    # 2. 训练Transformer改进模型
    print("\n--- Training Improved Model (Transformer) ---")
    model = WellLogTransformer(input_dim=len(FEATURES), num_classes=NUM_CLASSES).to(DEVICE)
    criterion = FocalLoss(gamma=2.0) 
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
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
        print(f"Epoch [{epoch+1}/{EPOCHS}] | Loss: {train_loss/len(train_loader):.4f} | "
              f"Transformer Acc: {metrics['Accuracy']:.4f}, F1: {metrics['Macro-F1']:.4f}")
    
    # 保存模型
    torch.save(model.state_dict(), "models/transformer_weights.pth")
    print("Transformer weights saved to models/transformer_weights.pth")

if __name__ == "__main__":
    main()
