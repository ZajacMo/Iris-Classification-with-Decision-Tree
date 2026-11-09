"""Tests for dataset loading and splitting."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data_loader import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    describe_dataset,
    load_and_split_data,
    load_dataset,
)


def test_iris_dataset_integrity(iris_frame: pd.DataFrame) -> None:
    """The bundled dataset has the canonical iris shape and no NaNs."""
    assert len(iris_frame) == 150
    assert iris_frame[TARGET_COLUMN].nunique() == 3
    assert set(iris_frame.columns) == {TARGET_COLUMN, *FEATURE_COLUMNS}
    assert not iris_frame.isnull().any().any()


def test_iris_class_balance(iris_frame: pd.DataFrame) -> None:
    """The classic dataset holds 50 samples per class."""
    counts = iris_frame[TARGET_COLUMN].value_counts()
    assert set(counts.values) == {50}


def test_load_dataset_rejects_missing_file(tmp_path) -> None:
    """A non-existent path raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "nope.csv")


def test_load_dataset_rejects_missing_target(synthetic_csv, tmp_path) -> None:
    """A frame without the target column raises ValueError."""
    broken = pd.read_csv(synthetic_csv).drop(columns=[TARGET_COLUMN])
    path = tmp_path / "broken.csv"
    broken.to_csv(path, index=False)

    with pytest.raises(ValueError, match="species"):
        load_dataset(path)


def test_load_dataset_rejects_missing_values(tmp_path) -> None:
    """NaN values in the dataset raise ValueError."""
    path = tmp_path / "nan.csv"
    pd.DataFrame(
        {
            "sepal_length": [5.1, None],
            "sepal_width": [3.5, 3.0],
            "petal_length": [1.4, 1.5],
            "petal_width": [0.2, 0.2],
            "species": ["setosa", "setosa"],
        }
    ).to_csv(path, index=False)

    with pytest.raises(ValueError, match="missing values"):
        load_dataset(path)


def test_split_is_disjoint_and_stratified(iris_csv) -> None:
    """Train and test partitions are disjoint and keep class proportions."""
    X_train, X_test, y_train, y_test = load_and_split_data(
        iris_csv, test_size=0.2, random_state=42
    )

    assert len(X_train) == 120
    assert len(X_test) == 30

    # Disjoint: no shared index values between the partitions.
    assert set(X_train.index).isdisjoint(set(X_test.index))
    assert set(y_train.index).isdisjoint(set(y_test.index))

    # Stratified: every class keeps its 80/20 ratio.
    total = y_train.value_counts() + y_test.value_counts()
    for label in total.index:
        assert y_test.value_counts()[label] == pytest.approx(
            total[label] * 0.2, abs=1
        )


def test_split_is_reproducible(iris_csv) -> None:
    """The same seed yields the same partition."""
    first = load_and_split_data(iris_csv, random_state=7)
    second = load_and_split_data(iris_csv, random_state=7)

    pd.testing.assert_frame_equal(first[0], second[0])
    pd.testing.assert_series_equal(first[2], second[2])


def test_describe_dataset_reports_shape(iris_frame: pd.DataFrame) -> None:
    """The dataset summary reports the expected counts."""
    summary = describe_dataset(iris_frame)

    assert summary["n_samples"] == 150
    assert summary["n_features"] == 4
    assert summary["class_names"] == ["setosa", "versicolor", "virginica"]
    assert summary["class_counts"]["setosa"] == 50
