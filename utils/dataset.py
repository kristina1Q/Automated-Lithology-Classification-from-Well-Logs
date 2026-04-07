import torch
from torch.utils.data import Dataset
import numpy as np
from sklearn.preprocessing import StandardScaler

class WellLogDataset(Dataset):
    def __init__(self, data_x, data_y, window_size=64):
        """
        测井数据滑窗数据集 (直接接收npy数组)
        :param data_x: 特征数组 (N, Features)
        :param data_y: 标签数组 (N,)
        :param window_size: 序列滑窗大小
        """
        self.window_size = window_size
        self.data_x = data_x
        self.data_y = data_y
        
        # 序列总长度
        self.length = len(self.data_x) - window_size + 1

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        x_seq = self.data_x[idx : idx + self.window_size]
        y_label = self.data_y[idx + self.window_size - 1]
        
        return torch.tensor(x_seq, dtype=torch.float32), torch.tensor(y_label, dtype=torch.long)
