import pandas as pd
from sklearn.model_selection import train_test_split


def load_and_split_data(file_path, test_size=0.2, random_state=42):
    """加载数据集并划分为训练集和测试集"""
    # 读取CSV文件
    df = pd.read_csv(file_path)
    
    # 分割特征和目标变量
    X = df.drop('species', axis=1)
    y = df['species']
    
    # 划分训练集和测试集（使用分层抽样保持类别比例）
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    return X_train, X_test, y_train, y_test