"""Baseline decision tree training and evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.tree import DecisionTreeClassifier

from src.data_loader import load_and_split_data

# The original project used a deliberately shallow tree to make the
# "before vs after tuning" contrast visible. These are the defaults that
# reproduce that behaviour.
DEFAULT_MAX_DEPTH = 2
DEFAULT_MIN_SAMPLES_SPLIT = 10
DEFAULT_RANDOM_STATE = 42


def train_decision_tree(
    max_depth: Optional[int] = DEFAULT_MAX_DEPTH,
    min_samples_split: int = DEFAULT_MIN_SAMPLES_SPLIT,
    min_samples_leaf: int = 1,
    random_state: int = DEFAULT_RANDOM_STATE,
    data_path: Optional[str | Path] = None,
    test_size: float = 0.2,
    output_dir: Optional[str | Path] = None,
) -> Tuple[
    DecisionTreeClassifier,
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
    pd.Series,
    float,
]:
    """Train a baseline decision tree and evaluate it on a held-out split.

    Args:
        max_depth: Maximum depth of the tree. ``None`` means unbounded.
        min_samples_split: Minimum samples required to split an internal node.
        min_samples_leaf: Minimum samples required at a leaf node.
        random_state: Seed controlling the split and tree construction.
        data_path: Path to the CSV dataset. Defaults to ``data/iris.csv``
            relative to the repository root.
        test_size: Proportion of samples reserved for the test set.
        output_dir: Directory for the metrics file. Defaults to ``results/``
            relative to the repository root.

    Returns:
        A tuple of ``(model, X_train, X_test, y_train, y_test, y_test_pred,
        test_accuracy)``.
    """
    repo_root = Path(__file__).resolve().parent.parent
    if data_path is None:
        data_path = repo_root / "data" / "iris.csv"
    if output_dir is None:
        output_dir = repo_root / "results"

    X_train, X_test, y_train, y_test = load_and_split_data(
        data_path, test_size=test_size, random_state=random_state
    )

    model = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
    )
    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_accuracy = accuracy_score(y_train, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    class_report = classification_report(y_test, y_test_pred)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    metrics_path = output_path / "base_model_metrics.txt"
    with open(metrics_path, "w", encoding="utf-8") as handle:
        handle.write("Baseline decision tree - evaluation metrics\n")
        handle.write(f"max_depth: {max_depth}\n")
        handle.write(f"min_samples_split: {min_samples_split}\n")
        handle.write(f"min_samples_leaf: {min_samples_leaf}\n")
        handle.write(f"random_state: {random_state}\n")
        handle.write(f"train accuracy: {train_accuracy:.4f}\n")
        handle.write(f"test accuracy: {test_accuracy:.4f}\n\n")
        handle.write("Classification report:\n")
        handle.write(class_report)

    return model, X_train, X_test, y_train, y_test, y_test_pred, test_accuracy


__all__ = [
    "DEFAULT_MAX_DEPTH",
    "DEFAULT_MIN_SAMPLES_SPLIT",
    "DEFAULT_RANDOM_STATE",
    "train_decision_tree",
]
