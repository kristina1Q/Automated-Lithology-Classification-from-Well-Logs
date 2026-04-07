from sklearn.ensemble import RandomForestClassifier
import numpy as np

class BaselineModel:
    """
    基于传统机器学习的基线模型，由于RF无法直接良好处理序列，
    我们将窗口内的特征展平作为输入（或者只取中心点）。
    此处的实现将各个时刻的特征平铺（Flatten）后输入给RF。
    """
    def __init__(self, n_estimators=100, random_state=42):
        self.model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
        
    def train(self, dataloader):
        X_train, y_train = [], []
        # 从Dataloader提取所有数据并展平
        for x, y in dataloader:
            # x shape: (Batch, Seq_len, Feature) -> (Batch, Seq_len * Feature)
            x_flat = x.numpy().reshape(x.shape[0], -1)
            X_train.append(x_flat)
            y_train.append(y.numpy())
            
        X_train = np.concatenate(X_train, axis=0)
        y_train = np.concatenate(y_train, axis=0)
        
        print("Training Random Forest Baseline...")
        self.model.fit(X_train, y_train)
        print("Baseline training completed.")
        
    def predict(self, dataloader):
        X_test, y_test = [], []
        for x, y in dataloader:
            x_flat = x.numpy().reshape(x.shape[0], -1)
            X_test.append(x_flat)
            y_test.append(y.numpy())
            
        X_test = np.concatenate(X_test, axis=0)
        y_test = np.concatenate(y_test, axis=0)
        
        preds = self.model.predict(X_test)
        return preds, y_test
