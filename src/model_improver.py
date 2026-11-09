"""Hyper-parameter tuning for the decision tree.

The tuned model is selected by nested-style evaluation: the grid search
runs inside repeated cross-validation on the training split, and the score
that is reported is the *cross-validated* mean and standard deviation of the
best candidate, not the accuracy of a single lucky hold-out split.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

from src.data_loader import load_and_split_data

DEFAULT_PARAM_GRID: Dict[str, list] = {
    "max_depth": [3, 4, 5, 6, 7, 8, None],
    "min_samples_split": [2, 3, 4, 5, 6],
    "min_samples_leaf": [1, 2, 3, 4],
    "criterion": ["gini", "entropy"],
    "max_features": ["sqrt", "log2", None],
}

#: A much smaller grid for fast runs (used by ``--quick`` and the tests).
QUICK_PARAM_GRID: Dict[str, list] = {
    "max_depth": [3, 5, None],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
    "criterion": ["gini", "entropy"],
}


def improve_decision_tree(
    data_path: Optional[str | Path] = None,
    test_size: float = 0.2,
    cv_folds: int = 5,
    n_repeats: int = 3,
    random_state: int = 42,
    output_dir: Optional[str | Path] = None,
    param_grid: Optional[Dict[str, list]] = None,
    n_jobs: int = 1,
) -> Tuple[DecisionTreeClassifier, Dict[str, object], float, float]:
    """Tune a decision tree and report a cross-validated accuracy estimate.

    Args:
        data_path: Path to the CSV dataset. Defaults to ``data/iris.csv``.
        test_size: Proportion of samples reserved for the test set.
        cv_folds: Folds per cross-validation repetition.
        n_repeats: Number of cross-validation repetitions.
        random_state: Seed controlling splitting and model construction.
        output_dir: Directory for metrics and plots.
        param_grid: Optional override of the searched parameter grid.
        n_jobs: Parallelism passed to scikit-learn. Defaults to ``1``
            because the grid search is fast enough serially and the
            process-pool start-up cost dominates on a dataset this size.

    Returns:
        A tuple of ``(best_model, best_params, cv_mean, cv_std)`` where
        ``best_model`` is fitted on the full training split.
    """
    repo_root = Path(__file__).resolve().parent.parent
    if data_path is None:
        data_path = repo_root / "data" / "iris.csv"
    if output_dir is None:
        output_dir = repo_root / "results"

    X_train, X_test, y_train, y_test = load_and_split_data(
        data_path, test_size=test_size, random_state=random_state
    )

    if param_grid is None:
        param_grid = DEFAULT_PARAM_GRID

    inner_cv = RepeatedStratifiedKFold(
        n_splits=cv_folds, n_repeats=n_repeats, random_state=random_state
    )

    grid_search = GridSearchCV(
        estimator=DecisionTreeClassifier(random_state=random_state),
        param_grid=param_grid,
        cv=inner_cv,
        scoring="accuracy",
        n_jobs=n_jobs,
        refit=True,
    )
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    best_params = dict(grid_search.best_params_)

    # The headline number: how the selected model generalises, estimated
    # across many folds rather than one split.
    outer_cv = RepeatedStratifiedKFold(
        n_splits=cv_folds, n_repeats=n_repeats, random_state=random_state + 1
    )
    outer_scores = cross_val_score(
        DecisionTreeClassifier(random_state=random_state, **best_params),
        X_train,
        y_train,
        cv=outer_cv,
        scoring="accuracy",
        n_jobs=n_jobs,
    )
    cv_mean = float(np.mean(outer_scores))
    cv_std = float(np.std(outer_scores))

    train_accuracy = accuracy_score(y_train, best_model.predict(X_train))
    test_accuracy = accuracy_score(y_test, best_model.predict(X_test))
    class_report = classification_report(y_test, best_model.predict(X_test))

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    metrics_path = output_path / "improved_model_metrics.txt"
    with open(metrics_path, "w", encoding="utf-8") as handle:
        handle.write("Tuned decision tree - evaluation metrics\n")
        handle.write(f"best params: {best_params}\n")
        handle.write(f"cross-validated accuracy: {cv_mean:.4f} +/- {cv_std:.4f}\n")
        handle.write(f"cv folds: {cv_folds} x {n_repeats} repeats\n")
        handle.write(f"train accuracy: {train_accuracy:.4f}\n")
        handle.write(f"held-out test accuracy: {test_accuracy:.4f}\n\n")
        handle.write("Classification report (held-out test split):\n")
        handle.write(class_report)

    print("Best hyperparameters:", best_params)
    print(f"Cross-validated accuracy: {cv_mean:.4f} +/- {cv_std:.4f}")
    print(f"Train accuracy: {train_accuracy:.4f}")
    print(f"Held-out test accuracy: {test_accuracy:.4f}")
    print(class_report)

    return best_model, best_params, cv_mean, cv_std


__all__ = [
    "DEFAULT_PARAM_GRID",
    "QUICK_PARAM_GRID",
    "improve_decision_tree",
]
