# 决策树鸢尾花分类

[English | README.md](README.md)

这是一个基于决策树算法的鸢尾花分类项目，旨在通过机器学习技术对鸢尾花数据集进行分类，并对比基础决策树模型与优化后的决策树模型的性能差异。

## 项目结构

项目采用模块化设计，将数据加载、模型训练、模型优化和结果可视化等功能分离，便于维护和扩展。

```
iris_classification/
├── main.py              # 主程序入口
├── data/                # 数据目录
│   └── iris.csv         # 鸢尾花数据集
├── src/                 # 源代码目录
│   ├── data_loader.py   # 数据加载和预处理模块
│   ├── model_trainer.py # 基础决策树模型训练模块
│   ├── model_improver.py # 决策树模型优化模块
│   └── visualization.py # 结果可视化模块
├── results/             # 结果输出目录
├── requirements.txt     # 项目依赖文件
└── README.md            # 项目说明文档
```

## 依赖项

项目使用Python 3.x版本，并依赖以下库：

- pandas==2.2.3
- scikit-learn==1.4.2
- matplotlib==3.8.4
- seaborn==0.13.2

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行项目

```bash
python main.py
```

运行后，程序会自动执行以下操作：
- 加载鸢尾花数据集并划分为训练集和测试集
- 训练基础决策树模型并评估性能
- 生成混淆矩阵、决策树可视化和特征重要性图表
- 训练优化后的决策树模型并评估性能

所有结果将保存在`results`目录中。

## 功能说明

### 1. 数据加载

`data_loader.py`模块负责从CSV文件中加载数据，并将其划分为训练集和测试集，以支持后续模型训练和评估。

### 2. 基础决策树模型

`model_trainer.py`模块实现了基础的决策树分类器，为了展示优化效果，基础模型参数被刻意限制：
- 最大深度固定为2
- 最小分裂样本数固定为10

### 3. 优化决策树模型

`model_improver.py`模块通过网格搜索（GridSearchCV）对决策树的多个超参数进行优化，包括：
- 最大深度 (max_depth)
- 最小分裂样本数 (min_samples_split)
- 最小叶节点样本数 (min_samples_leaf)
- 划分标准 (criterion)
- 最大特征数 (max_features)

### 4. 可视化

`visualization.py`模块提供了多种可视化功能：
- 混淆矩阵：展示模型的分类结果和错误情况
- 决策树结构：直观展示决策树的分裂过程
- 特征重要性：分析各个特征对分类结果的贡献程度

## 结果解释

运行程序后，`results`目录将生成以下文件：

1. **base_model_metrics.txt**：基础模型的评估指标，包括训练集和测试集准确率、分类报告等
2. **confusion_matrix.png**：基础模型的混淆矩阵可视化
3. **decision_tree.png**：基础模型的决策树结构可视化
4. **feature_importance.png**：基础模型的特征重要性可视化
5. **improved_model_metrics.txt**：优化模型的评估指标
6. **improved_confusion_matrix.png**：优化模型的混淆矩阵可视化
7. **improved_decision_tree.png**：优化模型的决策树结构可视化
8. **improved_feature_importance.png**：优化模型的特征重要性可视化

## 性能对比

- 基础模型：由于参数被限制，测试集准确率通常在0.93-0.97之间
- 优化模型：通过网格搜索找到最优参数组合，测试集准确率可达1.0

这种差异清晰地展示了超参数调优对模型性能的重要影响。