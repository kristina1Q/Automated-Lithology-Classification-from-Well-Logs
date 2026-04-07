import os
import pandas as pd
import numpy as np
import shutil
from sklearn.preprocessing import StandardScaler

# FORCE 2020 官网给出的岩性对应字典 (12个类别)
LITHO_DICT = {
    30000: 0,  # Sandstone
    65030: 1,  # Sandstone/Shale
    65000: 2,  # Shale
    80000: 3,  # Marl
    74000: 4,  # Dolomite
    70000: 5,  # Limestone
    70032: 6,  # Chalk
    88000: 7,  # Halite
    86000: 8,  # Anhydrite
    99000: 9,  # Tuff
    90000: 10, # Coal
    93000: 11  # Basement
}

def preprocess_force2020(raw_path, save_dir):
    print("Reading raw dataset...")
    # 我们以某个团队上传在github仓库中的完整训练集为数据源
    df = pd.read_csv(raw_path, sep=';')
    
    # 选取典型的5条测井曲线以及岩性标签
    features = ['GR', 'SP', 'DTC', 'RHOB', 'NPHI']
    target = 'FORCE_2020_LITHOFACIES_LITHOLOGY'
    
    # 丢弃没有标签的行
    df = df.dropna(subset=[target])
    
    # 岩性编码转换 (12个类别映射到 0~11)
    df['Label'] = df[target].map(LITHO_DICT)
    # 处理部分未能匹配到的标签
    df = df.dropna(subset=['Label'])
    df['Label'] = df['Label'].astype(int)
    
    # 缺失值前向填充，再均值填充或0填充
    df[features] = df[features].ffill().bfill().fillna(0)
    
    # 标准化
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(df[features].values)
    labels = df['Label'].values
    
    # 将属于不同井的数据直接拼在一起。为避免滑窗越界严重，在实际工程中需按 WELL 字段分组处理。此处简化为直接8:2拆分。
    split_idx = int(len(scaled_features) * 0.8)
    
    train_x = scaled_features[:split_idx]
    train_y = labels[:split_idx]
    
    test_x = scaled_features[split_idx:]
    test_y = labels[split_idx:]
    
    # 保存结果到 processed 目录
    os.makedirs(save_dir, exist_ok=True)
    np.save(os.path.join(save_dir, 'train_x.npy'), train_x)
    np.save(os.path.join(save_dir, 'train_y.npy'), train_y)
    np.save(os.path.join(save_dir, 'test_x.npy'), test_x)
    np.save(os.path.join(save_dir, 'test_y.npy'), test_y)
    
    print(f"Data saved to {save_dir}.")
    print(f"Train shape: X={train_x.shape}, Y={train_y.shape}")
    print(f"Test shape: X={test_x.shape}, Y={test_y.shape}")

if __name__ == "__main__":
    # GitHub克隆下来的相对路径
    raw_csv_path = 'data/raw/force2020/lithology_competition/code/GIR/train.csv'
    # 统一存放在我们约定的 data/raw 供后续浏览
    target_raw_csv = 'data/raw/train.csv'
    
    if os.path.exists(raw_csv_path):
        shutil.copy(raw_csv_path, target_raw_csv)
    
    preprocess_force2020(target_raw_csv, 'data/processed')
