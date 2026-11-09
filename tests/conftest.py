"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Return the repository root directory.

    Returns:
        The absolute path of the repository root.
    """
    return REPO_ROOT


@pytest.fixture(scope="session")
def iris_csv(repo_root: Path) -> Path:
    """Return the path of the bundled iris dataset.

    Returns:
        Path to ``data/iris.csv``.
    """
    return repo_root / "data" / "iris.csv"


@pytest.fixture(scope="session")
def iris_frame(iris_csv: Path) -> pd.DataFrame:
    """Load the bundled iris dataset.

    Returns:
        The dataset as a dataframe.
    """
    return pd.read_csv(iris_csv)


@pytest.fixture
def synthetic_csv(tmp_path: Path) -> Path:
    """Write a tiny synthetic iris-like CSV for fast tests.

    The fixture deliberately contains fewer rows than the real dataset so
    the test suite stays fast and never depends on the bundled data.

    Returns:
        Path to the generated CSV file.
    """
    rng = np.random.default_rng(0)
    rows = []
    for label, centre in (
        ("setosa", (5.0, 3.4, 1.5, 0.2)),
        ("versicolor", (5.9, 2.8, 4.3, 1.3)),
        ("virginica", (6.6, 3.0, 5.6, 2.0)),
    ):
        for _ in range(8):
            values = rng.normal(centre, 0.12, size=4).round(2)
            rows.append(
                [
                    values[0],
                    values[1],
                    values[2],
                    values[3],
                    label,
                ]
            )
    frame = pd.DataFrame(
        rows,
        columns=[
            "sepal_length",
            "sepal_width",
            "petal_length",
            "petal_width",
            "species",
        ],
    )
    target = tmp_path / "synthetic_iris.csv"
    frame.to_csv(target, index=False)
    return target
