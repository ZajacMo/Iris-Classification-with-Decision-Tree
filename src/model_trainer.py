import os
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
from src.data_loader import load_and_split_data


def train_decision_tree(max_depth=None, min_samples_split=2, random_state=42):
    """训练决策树模型并返回评估指标"""
    # 构建数据路径
    data_path = os.path.join(os.path.dirname(__file__), '../data/iris.csv')
    
    # 加载并划分数据集
    X_train, X_test, y_train, y_test = load_and_split_data(data_path)
    
    # 初始化决策树模型
    model = DecisionTreeClassifier(max_depth=2, min_samples_split=10, random_state=42)
    
    # 训练模型
    model.fit(X_train, y_train)
    
    # 预测
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # 计算评估指标
    train_accuracy = accuracy_score(y_train, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    class_report = classification_report(y_test, y_test_pred)
    
    # 保存指标到结果文件
    results_dir = os.path.join(os.path.dirname(__file__), '../results')
    os.makedirs(results_dir, exist_ok=True)
    metrics_path = os.path.join(results_dir, 'base_model_metrics.txt')
    
    with open(metrics_path, 'w') as f:
        f.write("基础决策树模型评估指标\n")
        f.write(f"最大深度: 2\n")
        f.write(f"最小分裂样本数: 10\n")
        f.write(f"训练集准确率: {train_accuracy:.4f}\n")
        f.write(f"测试集准确率: {test_accuracy:.4f}\n\n")
        f.write("分类报告:\n")
        f.write(class_report)
    
    base_accuracy = test_accuracy
    return model, X_train, X_test, y_train, y_test, y_test_pred, base_accuracy