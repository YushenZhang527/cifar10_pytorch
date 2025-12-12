# src/utils.py
import matplotlib.pyplot as plt
import os
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

def plot_comparison(history_no_aug, history_with_aug, save_path):
    """
    绘制训练过程对比曲线 (Loss & Accuracy)
    """
    epochs = range(1, len(history_no_aug['train_loss']) + 1)

    plt.figure(figsize=(16, 6))

    # 1. Accuracy 对比
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history_no_aug['val_acc'], 'r--', label='No Aug (Val)')
    plt.plot(epochs, history_no_aug['train_acc'], 'r:', alpha=0.3, label='No Aug (Train)')
    plt.plot(epochs, history_with_aug['val_acc'], 'b-', label='With Aug (Val)')
    plt.plot(epochs, history_with_aug['train_acc'], 'b:', alpha=0.3, label='With Aug (Train)')
    plt.title('Accuracy Comparison')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 2. Loss 对比
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history_no_aug['val_loss'], 'r--', label='No Aug (Val)')
    plt.plot(epochs, history_with_aug['val_loss'], 'b-', label='With Aug (Val)')
    plt.title('Validation Loss Comparison')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    if not os.path.exists(os.path.dirname(save_path)):
        os.makedirs(os.path.dirname(save_path))
    plt.savefig(save_path)
    plt.close()

def save_confusion_matrix(y_true, y_pred, class_names, save_path):
    """
    绘制并保存混淆矩阵热力图
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def save_classification_report(y_true, y_pred, class_names, save_dir, prefix):
    """
    保存分类报告为 CSV 和 可视化图表
    """
    # 1. 获取字典格式的报告
    report_dict = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    
    # 2. 保存为 CSV (数据)
    df = pd.DataFrame(report_dict).transpose()
    csv_path = os.path.join(save_dir, f"{prefix}_report.csv")
    df.to_csv(csv_path)
    
    # 3. 保存为热力图 (可视化)
    # 移除 'accuracy' 行以便更好地显示 heatmap (因为 accuracy 只有 precision 这一列有意义)
    if 'accuracy' in df.index:
        plot_df = df.drop('accuracy')
    else:
        plot_df = df
        
    plt.figure(figsize=(10, 6))
    sns.heatmap(plot_df.iloc[:, :-1], annot=True, cmap="YlGnBu", fmt=".4f")
    plt.title(f'Classification Report - {prefix}')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{prefix}_report_heatmap.png"))
    plt.close()

def evaluate_and_save(y_true, y_pred, class_names, save_dir, prefix):
    """
    主评估函数：不输出到终端，全部保存为文件
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        
    # 保存混淆矩阵图
    cm_path = os.path.join(save_dir, f"{prefix}_confusion_matrix.png")
    save_confusion_matrix(y_true, y_pred, class_names, cm_path)
    
    # 保存分类报告 (CSV + 图片)
    save_classification_report(y_true, y_pred, class_names, save_dir, prefix)