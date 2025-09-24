# Iris Classification with Decision Tree

[中文 | README_CN.md](README_CN.md)

This is an Iris flower classification project based on the Decision Tree algorithm. The goal is to classify Iris flower data using machine learning techniques and compare the performance differences between a basic Decision Tree model and an optimized Decision Tree model.

## Project Structure

The project adopts a modular design, separating functions such as data loading, model training, model optimization, and result visualization for easier maintenance and extension.

```
iris_classification/
├── main.py              # Main program entry
├── data/                # Data directory
│   └── iris.csv         # Iris dataset
├── src/                 # Source code directory
│   ├── data_loader.py   # Data loading and preprocessing module
│   ├── model_trainer.py # Basic Decision Tree model training module
│   ├── model_improver.py # Decision Tree model optimization module
│   └── visualization.py # Result visualization module
├── results/             # Result output directory
├── requirements.txt     # Project dependency file
└── README.md            # Project documentation
```

## Dependencies

The project uses Python 3.x and relies on the following libraries:

- pandas==2.2.3
- scikit-learn==1.4.2
- matplotlib==3.8.4
- seaborn==0.13.2

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Project

```bash
python main.py
```

After running, the program will automatically perform the following operations:
- Load the Iris dataset and split it into training and test sets
- Train the basic Decision Tree model and evaluate its performance
- Generate confusion matrix, Decision Tree visualization, and feature importance charts
- Train the optimized Decision Tree model and evaluate its performance

All results will be saved in the `results` directory.

## Feature Description

### 1. Data Loading

The `data_loader.py` module is responsible for loading data from CSV files and splitting it into training and test sets to support subsequent model training and evaluation.

### 2. Basic Decision Tree Model

The `model_trainer.py` module implements a basic Decision Tree classifier. To demonstrate the optimization effect, the basic model parameters are deliberately limited:
- Maximum depth fixed at 2
- Minimum samples split fixed at 10

### 3. Optimized Decision Tree Model

The `model_improver.py` module optimizes multiple hyperparameters of the Decision Tree through GridSearchCV, including:
- Maximum depth (max_depth)
- Minimum samples split (min_samples_split)
- Minimum samples leaf (min_samples_leaf)
- Splitting criterion (criterion)
- Maximum features (max_features)

### 4. Visualization

The `visualization.py` module provides multiple visualization functions:
- Confusion matrix: Displays the model's classification results and error conditions
- Decision Tree structure: Intuitively shows the splitting process of the Decision Tree
- Feature importance: Analyzes the contribution of each feature to the classification results

## Result Interpretation

After running the program, the `results` directory will generate the following files:

1. **base_model_metrics.txt**: Evaluation metrics for the basic model, including training and test set accuracy, classification report, etc.
2. **confusion_matrix.png**: Confusion matrix visualization for the basic model
3. **decision_tree.png**: Decision Tree structure visualization for the basic model
4. **feature_importance.png**: Feature importance visualization for the basic model
5. **improved_model_metrics.txt**: Evaluation metrics for the optimized model
6. **improved_confusion_matrix.png**: Confusion matrix visualization for the optimized model
7. **improved_decision_tree.png**: Decision Tree structure visualization for the optimized model
8. **improved_feature_importance.png**: Feature importance visualization for the optimized model

## Performance Comparison

- Basic model: Due to parameter limitations, the test set accuracy is usually between 0.93-0.97
- Optimized model: By finding the optimal parameter combination through grid search, the test set accuracy can reach 1.0

This difference clearly demonstrates the important impact of hyperparameter tuning on model performance.