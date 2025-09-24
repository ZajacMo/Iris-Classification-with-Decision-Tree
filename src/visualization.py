import os
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端避免Tkinter线程问题
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import plot_tree
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.tree import export_graphviz, plot_tree

# 设置 matplotlib 支持中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体字体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    """绘制混淆矩阵并保存"""
    cm = confusion_matrix(y_true, y_pred, labels=class_names)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap=plt.cm.Blues)
    plt.title('混淆矩阵')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_decision_tree(model, feature_names, class_names, save_path):
    """绘制决策树并保存"""
    plt.figure(figsize=(20,10))
    plot_tree(
        model,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        fontsize=10
    )
    plt.tight_layout()
    plt.savefig(f'{save_path}.png', dpi=300, bbox_inches='tight')
    plt.close()  # 显式关闭图形释放资源


def plot_feature_importance(model, feature_names, save_path):
    """绘制特征重要性并保存"""
    importance = model.feature_importances_
    indices = importance.argsort()[::-1]
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x=importance[indices], y=[feature_names[i] for i in indices])
    plt.title('特征重要性')
    plt.xlabel('重要性分数')
    plt.ylabel('特征名称')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()