"""End-to-end smoke test for the command-line interface."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import main as cli


def test_cli_parser_defaults() -> None:
    """The parser exposes the documented defaults."""
    args = cli.build_parser().parse_args([])

    assert args.seed == 42
    assert args.cv == 5
    assert args.repeats == 5
    assert args.lang == "en"
    assert args.quick is False


def test_cli_rejects_invalid_repeats(synthetic_csv, tmp_path: Path) -> None:
    """A nonsensical repeat count is rejected up front."""
    with pytest.raises(SystemExit):
        cli.main(
            [
                "--data",
                str(synthetic_csv),
                "--repeats",
                "0",
                "--output-dir",
                str(tmp_path),
            ]
        )


def test_cli_end_to_end(synthetic_csv, tmp_path: Path) -> None:
    """A full run produces every expected artefact."""
    exit_code = cli.main(
        [
            "--data",
            str(synthetic_csv),
            "--cv",
            "3",
            "--repeats",
            "1",
            "--output-dir",
            str(tmp_path),
            "--quick",
        ]
    )

    assert exit_code == 0

    for name in (
        "base_model_metrics.txt",
        "improved_model_metrics.txt",
        "confusion_matrix.png",
        "decision_tree.png",
        "feature_importance.png",
        "benchmark_comparison.png",
        "benchmark_results.json",
    ):
        assert (tmp_path / name).is_file(), f"missing artefact: {name}"

    payload = json.loads(
        (tmp_path / "benchmark_results.json").read_text(encoding="utf-8")
    )
    assert "models" in payload
    assert payload["evaluation"]["cv_folds"] == 3
