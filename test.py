import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
import math

# ==========================================
# 1. 数据集定义与预处理 (Dataset & Preprocessing)
# ==========================================
class WellLogDataset(Dataset):
    def __init__(self, dataframe, features, target, window_size=64):
        """
        测井数据滑窗数据集
        :param dataframe: 包含测井曲线和标签的pandas DataFrame
        :param features: 测井特征列名列表 (如 ['GR', 'SP', 'RHOB'])
        :param target: 目标标签列名
        :param window_size: 序列滑窗大小 (默认64个采样点)
        """
        self.window_size = window_size
        
        # 数据清洗：前向填充缺失值 (对应报告 2.5.1)
        df_clean = dataframe.copy()
        df_clean[features] = df_clean[features].ffill().fillna(0)
        
        # 标准化
        self.scaler = StandardScaler()
        self.data_x = self.scaler.fit_transform(df_clean[features].values)
        self.data_y = df_clean[target].values
        
        # 序列总长度
        self.length = len(self.data_x) - window_size + 1

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # 截取长度为 window_size 的特征序列
        x_seq = self.data_x[idx : idx + self.window_size]
        # 取该窗口最中心或最后一个点的标签作为预测目标 (此处以最后一个点为例)
        y_label = self.data_y[idx + self.window_size - 1]
        
        return torch.tensor(x_seq, dtype=torch.float32), torch.tensor(y_label, dtype=torch.long)

# ==========================================
# 2. 模型设计 (Transformer Model)
# ==========================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: (batch_size, seq_len, d_model)
        seq_len = x.size(1)
        x = x + self.pe[:seq_len, :].unsqueeze(0)
        return x

class WellLogTransformer(nn.Module):
    def __init__(self, input_dim, num_classes, d_model=64, nhead=4, num_layers=3, dropout=0.2):
        super(WellLogTransformer, self).__init__()
        # 特征维度映射
        self.feature_embed = nn.Linear(input_dim, d_model)
        # 位置编码 (注入深度序列信息)
        self.pos_encoder = PositionalEncoding(d_model)
        
        # Transformer 编码器层
        encoder_layers = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)
        
        # 分类头
        self.fc = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        # x shape: (batch_size, seq_len, input_dim)
        x = self.feature_embed(x)
        x = self.pos_encoder(x)
        
        # 通过 Transformer
        out = self.transformer_encoder(x)
        
        # 取序列最后一个时间步的特征进行分类
        out_last_step = out[:, -1, :] 
        
        # 分类输出
        logits = self.fc(out_last_step)
        return logits

# ==========================================
# 3. 损失函数 (Focal Loss 解决样本不平衡)
# ==========================================
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        """
        多分类 Focal Loss (对应报告 2.5.3)
        """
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

# ==========================================
# 4. 训练与评估主流程
# ==========================================
def train_and_evaluate():
    # --- 超参数设置 ---
    WINDOW_SIZE = 64
    BATCH_SIZE = 128
    EPOCHS = 10
    LR = 1e-4
    NUM_CLASSES = 3  # 假设分为3类岩性：0-砂岩, 1-泥岩, 2-碳酸盐岩
    FEATURES = ['GR', 'SP', 'DT', 'RHOB', 'NPHI'] # 假定使用的5条测井曲线
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {DEVICE}")

    # --- 生成模拟数据 (在实际项目中请替换为读取 FORCE 2020 数据集) ---
    print("Generating synthetic well log data for demonstration...")
    num_samples = 5000
    dummy_data = {feat: np.random.randn(num_samples) for feat in FEATURES}
    dummy_data['Lithology'] = np.random.randint(0, NUM_CLASSES, size=num_samples) # 随机标签
    df = pd.DataFrame(dummy_data)
    
    # 划分训练集和测试集 (简单按顺序划分模拟两口不同的井)
    train_df = df.iloc[:4000]
    test_df = df.iloc[4000:]

    # 构建 DataLoader
    train_dataset = WellLogDataset(train_df, FEATURES, 'Lithology', window_size=WINDOW_SIZE)
    test_dataset = WellLogDataset(test_df, FEATURES, 'Lithology', window_size=WINDOW_SIZE)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # --- 初始化模型、损失函数和优化器 ---
    model = WellLogTransformer(input_dim=len(FEATURES), num_classes=NUM_CLASSES).to(DEVICE)
    # 若某类岩性极少，可设置 alpha 参数，如 alpha=[0.2, 0.5, 0.3]
    criterion = FocalLoss(gamma=2.0) 
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)

    # --- 训练循环 ---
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
            
        # --- 评估循环 ---
        model.eval()
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
                outputs = model(batch_x)
                _, preds = torch.max(outputs, 1)
                
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(batch_y.cpu().numpy())
                
        # 计算指标 (对应报告 2.6)
        acc = accuracy_score(all_targets, all_preds)
        macro_f1 = f1_score(all_targets, all_preds, average='macro')
        
        print(f"Epoch [{epoch+1}/{EPOCHS}] | "
              f"Train Loss: {train_loss/len(train_loader):.4f} | "
              f"Test Acc: {acc:.4f} | Test Macro F1: {macro_f1:.4f}")

if __name__ == "__main__":
    train_and_evaluate()