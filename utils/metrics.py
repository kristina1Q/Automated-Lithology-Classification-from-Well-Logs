from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

def calculate_sequence_metrics(targets, preds):
    """
    计算序列分类指标
    [指标选择理由]：
    1. Accuracy (准确率)：反映模型整体对标签预测的准确程度。由于岩性分布可能不平衡，我们通常不能只看准确率。
    2. Macro-F1 (宏平均F1得分)：计算每个类别的F1值再取平均，对于岩性分类中极少出现的类别更为公平，避免被大类主导。

    （其他常见任务评价指标示例解释）：
    - mAP (平均精度均值)：常用于目标检测和信息检索，计算所有类别 Precision-Recall 曲线下面积的均值。测井分层不属于由于不同 IoU 阈值的物体框匹配任务，所以没有优先使用。
    - BLEU 分数：用于机器翻译任务，衡量生成序列与参考序列之间的n-gram重合度。由于在此任务中不存在序列“翻译/生成”和自由拼写，不适用于本场景。
    """
    acc = accuracy_score(targets, preds)
    macro_f1 = f1_score(targets, preds, average='macro')
    cm = confusion_matrix(targets, preds)
    
    return {
        "Accuracy": acc,
        "Macro-F1": macro_f1,
        "Confusion Matrix": cm
    }
