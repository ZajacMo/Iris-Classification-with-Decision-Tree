import os
from src.model_trainer import train_decision_tree
from src.model_improver import improve_decision_tree
from src.visualization import plot_confusion_matrix, plot_decision_tree, plot_feature_importance


def main():
    # 训练基础决策树模型
    model, X_train, X_test, y_train, y_test, y_test_pred, base_accuracy = train_decision_tree()
    
    # 获取类别名称和特征名称
    class_names = y_train.unique()
    class_names.sort()
    feature_names = X_train.columns.tolist()
    
    # 创建结果目录
    results_dir = os.path.join(os.path.dirname(__file__), 'results')
    
    # 绘制并保存混淆矩阵
    cm_path = os.path.join(results_dir, 'confusion_matrix.png')
    plot_confusion_matrix(y_test, y_test_pred, class_names, cm_path)
    
    # 绘制并保存决策树
    tree_path = os.path.join(results_dir, 'decision_tree')
    plot_decision_tree(model, feature_names, class_names, tree_path)
    
    # 绘制并保存特征重要性
    fi_path = os.path.join(results_dir, 'feature_importance.png')
    plot_feature_importance(model, feature_names, fi_path)
    
    print(f"基础模型训练完成！测试集准确率: {base_accuracy:.4f}，结果已保存至results目录。")
    
    # 训练优化后的决策树模型
    best_model, best_params, test_accuracy = improve_decision_tree()
    
    print(f"优化模型训练完成！测试集准确率: {test_accuracy:.4f}，结果已保存至results目录。")


if __name__ == '__main__':
    main()