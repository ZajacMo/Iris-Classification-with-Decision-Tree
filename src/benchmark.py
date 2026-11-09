"""Multi-model benchmark under a shared evaluation protocol.

The point of this module is comparability: every classifier is scored with
the *same* repeated stratified cross-validation folds, so the resulting
numbers describe model quality rather than differences in how each model
happened to be evaluated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

#: Display order used for the benchmark table and the comparison chart.
BENCHMARK_ORDER: Tuple[str, ...] = (
    "DecisionTree",
    "RandomForest",
    "LogisticRegression",
    "KNN",
    "SVC(RBF)",
    "Dummy",
)


def _finite(value: float) -> Optional[float]:
    """Round a float, mapping non-finite values to ``None``.

    ``NaN`` and ``inf`` are not valid JSON numbers, so they are replaced
    before serialisation.

    Args:
        value: The float to normalise.

    Returns:
        The rounded float, or ``None`` when the value is not finite.
    """
    if value is None or not np.isfinite(value):
        return None
    return round(float(value), 6)


@dataclass
class BenchmarkResult:
    """Scores for one classifier.

    Attributes:
        name: Human-readable classifier name.
        mean_accuracy: Mean accuracy across all CV folds.
        std_accuracy: Standard deviation of accuracy across all CV folds.
        fold_accuracies: Individual fold accuracies.
        train_accuracy: Accuracy when fitted and scored on the full training
            set. A large gap versus ``mean_accuracy`` signals overfitting.
        fit_seconds: Wall-clock seconds spent fitting the model.
    """

    name: str
    mean_accuracy: float
    std_accuracy: float
    fold_accuracies: List[float] = field(default_factory=list)
    train_accuracy: float = float("nan")
    fit_seconds: float = 0.0

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON-serialisable representation.

        Returns:
            A dict of plain Python types. Non-finite floats are rendered as
            ``None`` because bare ``NaN`` is not valid JSON.
        """
        return {
            "name": self.name,
            "mean_accuracy": _finite(self.mean_accuracy),
            "std_accuracy": _finite(self.std_accuracy),
            "fold_accuracies": [_finite(a) for a in self.fold_accuracies],
            "train_accuracy": _finite(self.train_accuracy),
            "fit_seconds": _finite(self.fit_seconds),
        }


def build_models(random_state: int = 42) -> Dict[str, object]:
    """Construct the benchmark classifier suite.

    Scaling-sensitive models (logistic regression, KNN, SVM) are wrapped in
    a standardising pipeline. Without it, the centimetre-scale features of
    the iris dataset would let sepal length dominate the distance metric.

    Args:
        random_state: Seed for the models that support it.

    Returns:
        A mapping of display name to unfitted estimator.
    """
    return {
        "DecisionTree": DecisionTreeClassifier(random_state=random_state),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=random_state
        ),
        "LogisticRegression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, random_state=random_state)
        ),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "SVC(RBF)": make_pipeline(
            StandardScaler(), SVC(kernel="rbf", C=10.0, random_state=random_state)
        ),
        "Dummy": DummyClassifier(strategy="most_frequent"),
    }


def run_benchmark(
    features: pd.DataFrame,
    target: pd.Series,
    cv_folds: int = 5,
    n_repeats: int = 5,
    random_state: int = 42,
    models: Optional[Dict[str, object]] = None,
    n_jobs: int = 1,
) -> List[BenchmarkResult]:
    """Score every classifier under identical repeated stratified CV.

    Args:
        features: Feature matrix.
        target: Target labels.
        cv_folds: Number of folds per repetition.
        n_repeats: How many times to repeat the cross-validation.
        random_state: Seed controlling the fold assignment.
        models: Optional override of the model suite.
        n_jobs: Parallelism passed to scikit-learn. Use ``1`` for small
            datasets: the process-pool start-up cost dominates the actual
            fitting time on a dataset this size.

    Returns:
        A list of :class:`BenchmarkResult`, ordered by
        :data:`BENCHMARK_ORDER` for the models that are present.
    """
    if models is None:
        models = build_models(random_state=random_state)

    splitter = RepeatedStratifiedKFold(
        n_splits=cv_folds, n_repeats=n_repeats, random_state=random_state
    )

    results: List[BenchmarkResult] = []
    for name in BENCHMARK_ORDER:
        if name not in models:
            continue
        estimator = models[name]

        scores = cross_val_score(
            estimator,
            features,
            target,
            cv=splitter,
            scoring="accuracy",
            n_jobs=n_jobs,
        )

        start = time.perf_counter()
        estimator.fit(features, target)
        fit_seconds = time.perf_counter() - start
        train_accuracy = float(estimator.score(features, target))

        results.append(
            BenchmarkResult(
                name=name,
                mean_accuracy=float(np.mean(scores)),
                std_accuracy=float(np.std(scores)),
                fold_accuracies=[float(s) for s in scores],
                train_accuracy=train_accuracy,
                fit_seconds=fit_seconds,
            )
        )

    return results


def results_to_frame(results: Sequence[BenchmarkResult]) -> pd.DataFrame:
    """Convert benchmark results into a tidy dataframe.

    Args:
        results: The results to tabulate.

    Returns:
        A dataframe with one row per model, sorted by descending accuracy.
    """
    rows = [
        {
            "model": r.name,
            "mean_accuracy": r.mean_accuracy,
            "std_accuracy": r.std_accuracy,
            "train_accuracy": r.train_accuracy,
        }
        for r in results
    ]
    frame = pd.DataFrame(rows)
    return frame.sort_values("mean_accuracy", ascending=False).reset_index(drop=True)


def write_benchmark_json(
    results: Sequence[BenchmarkResult],
    output_dir: str | Path,
    metadata: Optional[Dict[str, object]] = None,
) -> str:
    """Write benchmark results to ``benchmark_results.json``.

    Args:
        results: The results to serialise.
        output_dir: Directory to write the file into.
        metadata: Extra key/value context, e.g. dataset summary and seeds.

    Returns:
        The path of the written file.
    """
    import json

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    target = output_path / "benchmark_results.json"

    payload: Dict[str, object] = {
        "models": [r.to_dict() for r in results],
    }
    if metadata:
        payload.update(metadata)

    with open(target, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return str(target)


__all__ = [
    "BENCHMARK_ORDER",
    "BenchmarkResult",
    "build_models",
    "results_to_frame",
    "run_benchmark",
    "write_benchmark_json",
]
