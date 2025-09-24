import os
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, classification_report
from src.data_loader import load_and_split_data
from src.visualization import plot_confusion_matrix, plot_decision_tree, plot_feature_importance


def improve_decision_tree():
    """通过网格搜索优化决策树超参数并评估改进模型"""
    # 构建数据路径
    data_path = os.path.join(os.path.dirname(__file__), '../data/iris.csv')
    
    # 加载并划分数据集
    X_train, X_test, y_train, y_test = load_and_split_data(data_path)
    
    # 定义参数网格
    param_grid = {
        'max_depth': [3, 4, 5, 6, 7, 8, None],
        'min_samples_split': [2, 3, 4, 5, 6],
        'min_samples_leaf': [1, 2, 3, 4],
        'criterion': ['gini', 'entropy'],
        'max_features': ['sqrt', 'log2', None]
    }
    
    # 初始化基础模型
    base_model = DecisionTreeClassifier(random_state=42)
    
    # 网格搜索交叉验证
    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=5,
        scoring='accuracy',
        n_jobs=-1
    )
    
    # 训练模型
    grid_search.fit(X_train, y_train)
    
    # 获取最佳模型
    best_model = grid_search.best_estimator_
    
    # 预测
    y_train_pred = best_model.predict(X_train)
    y_test_pred = best_model.predict(X_test)
    
    # 计算评估指标
    train_accuracy = accuracy_score(y_train, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    class_report = classification_report(y_test, y_test_pred)
    best_params = grid_search.best_params_
    
    # 打印优化结果
    print("最佳超参数:", best_params)
    print(f"优化后训练集准确率: {train_accuracy:.4f}")
    print(f"优化后测试集准确率: {test_accuracy:.4f}")
    print("优化后分类报告:\n", class_report)
    
    # 保存指标到结果文件
    results_dir = os.path.join(os.path.dirname(__file__), '../results')
    metrics_path = os.path.join(results_dir, 'improved_model_metrics.txt')
    
    with open(metrics_path, 'w') as f:
        f.write("优化后决策树模型评估指标\n")
        f.write(f"最佳超参数: {best_params}\n")
        f.write(f"训练集准确率: {train_accuracy:.4f}\n")
        f.write(f"测试集准确率: {test_accuracy:.4f}\n\n")
        f.write("分类报告:\n")
        f.write(class_report)
    
    # 可视化改进模型结果
    class_names = y_train.unique()
    class_names.sort()
    feature_names = X_train.columns.tolist()
    
    # 混淆矩阵
    cm_path = os.path.join(results_dir, 'improved_confusion_matrix.png')
    plot_confusion_matrix(y_test, y_test_pred, class_names, cm_path)
    
    # 决策树
    tree_path = os.path.join(results_dir, 'improved_decision_tree')
    plot_decision_tree(best_model, feature_names, class_names, tree_path)
    
    # 特征重要性
    fi_path = os.path.join(results_dir, 'improved_feature_importance.png')
    plot_feature_importance(best_model, feature_names, fi_path)
    
    return best_model, best_params, test_accuracy