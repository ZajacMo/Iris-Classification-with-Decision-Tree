"""Dataset loading and splitting utilities.

The Iris dataset used here is the classic Anderson/Fisher iris dataset
(UCI Machine Learning Repository, public domain). It contains 150 samples
with 4 numeric features and 3 classes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

TARGET_COLUMN = "species"
FEATURE_COLUMNS: Tuple[str, ...] = (
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
)


def load_dataset(file_path: str | Path) -> pd.DataFrame:
    """Read a CSV dataset and validate that it has the expected schema.

    Args:
        file_path: Path to a CSV file containing the ``species`` target
            column and the four sepal/petal measurement columns.

    Returns:
        The parsed dataframe.

    Raises:
        FileNotFoundError: If ``file_path`` does not exist.
        ValueError: If the target column is missing or the frame contains
            missing values.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    frame = pd.read_csv(path)

    if TARGET_COLUMN not in frame.columns:
        raise ValueError(
            f"Dataset must contain a '{TARGET_COLUMN}' column, found: "
            f"{list(frame.columns)}"
        )
    if frame.isnull().any().any():
        missing = frame.isnull().sum()
        raise ValueError(f"Dataset contains missing values:\n{missing[missing > 0]}")

    return frame


def load_and_split_data(
    file_path: str | Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load a dataset and split it into stratified train/test partitions.

    Stratification keeps the class proportions of the original dataset
    identical in both partitions, which matters for a 3-class dataset
    where one class is noticeably smaller than the others.

    Args:
        file_path: Path to the CSV dataset.
        test_size: Proportion of samples reserved for the test set.
        random_state: Seed controlling the split, for reproducibility.

    Returns:
        A ``(X_train, X_test, y_train, y_test)`` tuple.
    """
    frame = load_dataset(file_path)

    features = frame.drop(columns=TARGET_COLUMN)
    target = frame[TARGET_COLUMN]

    return train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )


def describe_dataset(frame: pd.DataFrame) -> dict:
    """Summarise a dataset for logging and reports.

    Args:
        frame: A dataframe containing the target column.

    Returns:
        A dict with sample count, feature names, class counts and per-class
        feature means.
    """
    class_counts = frame[TARGET_COLUMN].value_counts().sort_index()
    feature_means = (
        frame.groupby(TARGET_COLUMN)[list(FEATURE_COLUMNS)].mean().round(3)
        if all(column in frame.columns for column in FEATURE_COLUMNS)
        else pd.DataFrame()
    )

    return {
        "n_samples": int(len(frame)),
        "n_features": int(len(frame.columns) - 1),
        "feature_names": [c for c in frame.columns if c != TARGET_COLUMN],
        "class_names": list(class_counts.index),
        "class_counts": {str(k): int(v) for k, v in class_counts.items()},
        "class_feature_means": feature_means.to_dict(orient="index"),
    }
