import matplotlib.pyplot as plt
import numpy as np

def plot_logging_profile(depths, original_curve, true_labels, pred_labels, title="Log Profile Overlay"):
    """
    CV任务风格的可视化：预测结果叠加原始曲线（如断层检测风格）
    本例中我们将“岩性”预测标签以色带形式叠加在原始测井曲线上，直观展示分层情况。
    """
    plt.figure(figsize=(4, 10))
    # 绘制原始测井曲线
    plt.plot(original_curve, depths, color='black', label="Log Curve", linewidth=0.8)
    
    # 获取类别，用不同的颜色填充背景作为标签标注
    unique_labels = np.unique(true_labels)
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)+1))
    
    for i, label in enumerate(pred_labels):
        # 预测错误用红色标识，正确使用当前类别对应颜色
        color = colors[label] if label == true_labels[i] else 'red'
        plt.axhspan(depths[i]-0.5, depths[i]+0.5, color=color, alpha=0.3)
        
    plt.gca().invert_yaxis()  # 深度由于是从上到下增加所以需要反转
    plt.title(title)
    plt.xlabel('Log Value')
    plt.ylabel('Depth')
    plt.legend()
    plt.tight_layout()
    plt.savefig('profile_overlay.png')
    plt.close()

def plot_attention_heatmap(attention_weights, seq_tokens, title="Attention Heatmap"):
    """
    NLP任务风格的可视化：Attention 权重热力图（如法律条款分类）
    本例中我们显示模型对窗口内各个测井深度采样点的注意力权重。
    """
    plt.figure(figsize=(10, 8))
    # 显示注意力矩阵
    plt.imshow(attention_weights, cmap='viridis', aspect='auto')
    
    plt.colorbar(label='Attention Weight')
    plt.xticks(range(len(seq_tokens)), seq_tokens, rotation=45)
    plt.yticks(range(len(seq_tokens)), seq_tokens)
    plt.title(title)
    plt.xlabel('Key (Sample points in window)')
    plt.ylabel('Query (Sample points in window)')
    
    plt.tight_layout()
    plt.savefig('attention_heatmap.png')
    plt.close()
