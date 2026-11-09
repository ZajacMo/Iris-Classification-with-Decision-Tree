"""Tests for the baseline and tuned decision tree models."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.model_improver import QUICK_PARAM_GRID, improve_decision_tree
from src.model_trainer import train_decision_tree


def test_baseline_model_trains_and_predicts(iris_csv, tmp_path: Path) -> None:
    """The baseline model fits and produces predictions for every sample."""
    model, X_train, X_test, y_train, y_test, y_pred, accuracy = train_decision_tree(
        data_path=iris_csv, output_dir=tmp_path
    )

    assert len(y_pred) == len(y_test)
    assert set(y_pred).issubset(set(y_train.unique()))
    assert 0.0 <= accuracy <= 1.0
    assert model.predict(X_test).shape == y_test.shape


def test_baseline_respects_its_parameters(iris_csv, tmp_path: Path) -> None:
    """The declared arguments actually reach the estimator.

    Regression test: the parameters used to be ignored in favour of
    hard-coded values.
    """
    model, _, _, _, _, _, _ = train_decision_tree(
        max_depth=1,
        min_samples_split=2,
        min_samples_leaf=1,
        data_path=iris_csv,
        output_dir=tmp_path,
    )

    assert model.max_depth == 1
    assert model.min_samples_split == 2
    assert model.min_samples_leaf == 1


def test_baseline_defaults_match_documented_behaviour(iris_csv, tmp_path: Path) -> None:
    """The default call reproduces the original shallow-tree configuration."""
    model, _, _, _, _, _, _ = train_decision_tree(
        data_path=iris_csv, output_dir=tmp_path
    )

    assert model.max_depth == 2
    assert model.min_samples_split == 10


def test_baseline_writes_metrics(iris_csv, tmp_path: Path) -> None:
    """The metrics file is written to the requested output directory."""
    train_decision_tree(data_path=iris_csv, output_dir=tmp_path)

    metrics = tmp_path / "base_model_metrics.txt"
    assert metrics.is_file()
    assert "test accuracy" in metrics.read_text(encoding="utf-8")


def test_tuned_model_is_not_worse_than_baseline(iris_csv, tmp_path: Path) -> None:
    """Tuning does not degrade the cross-validated accuracy."""
    _, _, _, _, _, _, baseline_accuracy = train_decision_tree(
        data_path=iris_csv, output_dir=tmp_path
    )

    _, _, cv_mean, cv_std = improve_decision_tree(
        data_path=iris_csv,
        cv_folds=3,
        n_repeats=1,
        output_dir=tmp_path,
        param_grid=QUICK_PARAM_GRID,
    )

    assert cv_mean >= baseline_accuracy - 0.02
    assert cv_std >= 0.0


def test_tuned_model_reports_mean_and_std(iris_csv, tmp_path: Path) -> None:
    """The tuned evaluation reports a mean and a standard deviation."""
    _, best_params, cv_mean, cv_std = improve_decision_tree(
        data_path=iris_csv,
        cv_folds=3,
        n_repeats=2,
        output_dir=tmp_path,
        param_grid=QUICK_PARAM_GRID,
    )

    assert 0.0 <= cv_mean <= 1.0
    assert cv_std >= 0.0
    assert "max_depth" in best_params
    assert (tmp_path / "improved_model_metrics.txt").is_file()
