"""Tests for the multi-model benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.benchmark import (
    BENCHMARK_ORDER,
    build_models,
    results_to_frame,
    run_benchmark,
    write_benchmark_json,
)


def test_benchmark_covers_expected_models() -> None:
    """The default suite contains the documented classifiers."""
    models = build_models()

    for name in ("DecisionTree", "RandomForest", "LogisticRegression", "KNN", "SVC(RBF)"):
        assert name in models


def test_benchmark_scores_are_valid(synthetic_csv) -> None:
    """Every model produces a plausible accuracy under cross-validation."""
    from src.data_loader import load_dataset

    frame = load_dataset(synthetic_csv)
    features = frame.drop(columns="species")
    target = frame["species"]

    results = run_benchmark(features, target, cv_folds=3, n_repeats=1, random_state=0)

    assert len(results) == len(BENCHMARK_ORDER)
    for result in results:
        assert 0.0 <= result.mean_accuracy <= 1.0
        assert result.std_accuracy >= 0.0
        assert len(result.fold_accuracies) == 3
        assert result.fit_seconds >= 0.0


def test_dummy_classifier_establishes_a_floor(synthetic_csv) -> None:
    """The majority-class baseline scores below a trained classifier."""
    from src.data_loader import load_dataset

    frame = load_dataset(synthetic_csv)
    features = frame.drop(columns="species")
    target = frame["species"]

    results = run_benchmark(features, target, cv_folds=3, n_repeats=1, random_state=0)
    by_name = {r.name: r.mean_accuracy for r in results}

    assert by_name["Dummy"] < by_name["DecisionTree"]


def test_benchmark_json_is_valid_and_round_trips(synthetic_csv, tmp_path: Path) -> None:
    """The JSON artefact contains no NaN and parses back cleanly."""
    from src.data_loader import load_dataset

    frame = load_dataset(synthetic_csv)
    results = run_benchmark(
        frame.drop(columns="species"),
        frame["species"],
        cv_folds=3,
        n_repeats=1,
        random_state=0,
    )

    path = write_benchmark_json(results, tmp_path, metadata={"seed": 0})
    raw = Path(path).read_text(encoding="utf-8")

    assert "NaN" not in raw
    payload = json.loads(raw)
    assert len(payload["models"]) == len(results)
    assert payload["seed"] == 0


def test_results_to_frame_sorts_by_accuracy(synthetic_csv) -> None:
    """The results table is ordered from best to worst."""
    from src.data_loader import load_dataset

    frame = load_dataset(synthetic_csv)
    results = run_benchmark(
        frame.drop(columns="species"),
        frame["species"],
        cv_folds=3,
        n_repeats=1,
        random_state=0,
    )

    table = results_to_frame(results)
    accuracies = table["mean_accuracy"].tolist()
    assert accuracies == sorted(accuracies, reverse=True)
