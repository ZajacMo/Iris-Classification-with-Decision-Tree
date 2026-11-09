"""Command-line entry point for the iris classification benchmark.

Examples:
    python main.py
    python main.py --quick
    python main.py --cv 10 --repeats 10 --seed 7 --output-dir results
    python main.py --lang zh
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.benchmark import (  # noqa: E402
    results_to_frame,
    run_benchmark,
    write_benchmark_json,
)
from src.data_loader import describe_dataset, load_dataset  # noqa: E402
from src.model_improver import QUICK_PARAM_GRID, improve_decision_tree  # noqa: E402
from src.model_trainer import train_decision_tree  # noqa: E402
from src.visualization import (  # noqa: E402
    plot_benchmark_comparison,
    plot_confusion_matrix,
    plot_decision_tree,
    plot_feature_importance,
)

DEFAULT_DATA = REPO_ROOT / "data" / "iris.csv"
DEFAULT_OUTPUT = REPO_ROOT / "results"


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="iris-classification",
        description=(
            "Compare a decision tree against other classifiers on the UCI "
            "iris dataset using repeated stratified cross-validation."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help="Path to the CSV dataset.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed controlling splits and model construction.",
    )
    parser.add_argument(
        "--cv",
        type=int,
        default=5,
        help="Number of cross-validation folds per repetition.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Number of cross-validation repetitions.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Directory for generated artefacts.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help=(
            "Parallelism for scikit-learn. Keep at 1 for small datasets: the "
            "process-pool start-up cost dominates the fitting time."
        ),
    )
    parser.add_argument(
        "--lang",
        choices=("en", "zh"),
        default="en",
        help="Language for plot labels.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use a smaller search grid and fewer repeats for a fast run.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the full pipeline: baseline, tuned model and benchmark.

    Args:
        argv: Optional argument list, defaulting to ``sys.argv[1:]``.

    Returns:
        Process exit code.
    """
    args = build_parser().parse_args(argv)

    if args.repeats < 1:
        raise SystemExit("--repeats must be >= 1")
    if args.cv < 2:
        raise SystemExit("--cv must be >= 2")

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    repeats = 2 if args.quick else args.repeats

    print("=" * 60)
    print("Iris dataset")
    print("=" * 60)
    frame = load_dataset(args.data)
    summary = describe_dataset(frame)
    print(f"  samples        : {summary['n_samples']}")
    print(f"  features       : {summary['n_features']}")
    print(f"  classes        : {', '.join(summary['class_names'])}")
    print(f"  class counts   : {summary['class_counts']}")

    print()
    print("=" * 60)
    print("Baseline decision tree")
    print("=" * 60)
    (
        base_model,
        X_train,
        X_test,
        y_train,
        y_test,
        y_test_pred,
        base_accuracy,
    ) = train_decision_tree(
        random_state=args.seed,
        data_path=args.data,
        output_dir=output_dir,
    )
    print(f"  held-out test accuracy: {base_accuracy:.4f}")

    class_names = sorted(y_train.unique())
    feature_names = list(X_train.columns)

    plot_confusion_matrix(
        y_test, y_test_pred, class_names, output_dir / "confusion_matrix.png", lang=args.lang
    )
    plot_decision_tree(
        base_model, feature_names, class_names, output_dir / "decision_tree", lang=args.lang
    )
    plot_feature_importance(
        base_model, feature_names, output_dir / "feature_importance.png", lang=args.lang
    )

    print()
    print("=" * 60)
    print("Tuned decision tree")
    print("=" * 60)
    best_model, best_params, cv_mean, cv_std = improve_decision_tree(
        data_path=args.data,
        cv_folds=args.cv,
        n_repeats=repeats,
        random_state=args.seed,
        output_dir=output_dir,
        param_grid=QUICK_PARAM_GRID if args.quick else None,
        n_jobs=args.n_jobs,
    )
    plot_confusion_matrix(
        y_test,
        best_model.predict(X_test),
        class_names,
        output_dir / "improved_confusion_matrix.png",
        lang=args.lang,
    )
    plot_decision_tree(
        best_model, feature_names, class_names, output_dir / "improved_decision_tree", lang=args.lang
    )
    plot_feature_importance(
        best_model, feature_names, output_dir / "improved_feature_importance.png", lang=args.lang
    )

    print()
    print("=" * 60)
    print(f"Benchmark: {args.cv}-fold x {repeats} repeats stratified CV")
    print("=" * 60)
    benchmark_results = run_benchmark(
        frame.drop(columns="species"),
        frame["species"],
        cv_folds=args.cv,
        n_repeats=repeats,
        random_state=args.seed,
        n_jobs=args.n_jobs,
    )

    table = results_to_frame(benchmark_results)
    print(table.to_string(index=False))

    plot_benchmark_comparison(
        benchmark_results, output_dir / "benchmark_comparison.png", lang=args.lang
    )
    write_benchmark_json(
        benchmark_results,
        output_dir,
        metadata={
            "dataset": summary,
            "evaluation": {
                "cv_folds": args.cv,
                "repeats": repeats,
                "seed": args.seed,
                "scoring": "accuracy",
            },
            "tuned_decision_tree": {
                "best_params": best_params,
                "cv_mean_accuracy": cv_mean,
                "cv_std_accuracy": cv_std,
            },
            "baseline_decision_tree": {"held_out_test_accuracy": base_accuracy},
        },
    )

    print()
    print(f"Artefacts written to: {output_dir}")

    # Machine-readable summary for scripting.
    print(
        json.dumps(
            {
                "benchmark": [r.to_dict() for r in benchmark_results],
                "baseline_test_accuracy": base_accuracy,
                "tuned_cv_mean": cv_mean,
                "tuned_cv_std": cv_std,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
