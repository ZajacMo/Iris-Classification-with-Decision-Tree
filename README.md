# Iris Classification Benchmark

*[中文版本 | README_CN.md](README_CN.md)*

A reproducible comparison of classifiers on the classic UCI iris dataset,
built around a decision tree.

> **Why this repo exists.** Teaching material usually stops at "here is a
> decision tree, it scores 93%". That number alone tells you very little: on
> a dataset this small, a single train/test split is noisy enough that a
> *worse* model can appear to win. This repo therefore evaluates every
> classifier under **one shared protocol** — repeated stratified
> cross-validation — so the comparison reflects model quality rather than
> luck of the split. A majority-class `DummyClassifier` is included as a
> floor, so the numbers are interpretable rather than merely high.

---

## Contents

- [Dataset](#dataset)
- [Results](#results)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [Command-line options](#command-line-options)
- [Output artefacts](#output-artefacts)
- [Architecture](#architecture)
- [Evaluation protocol](#evaluation-protocol)
- [Reproducibility](#reproducibility)
- [Testing](#testing)
- [Project history](#project-history)
- [License](#license)

---

## Dataset

The [UCI Iris dataset](https://archive.ics.uci.edu/dataset/53/iris),
originally collected by Edgar Anderson and analysed by Ronald Fisher.

| Property | Value |
|---|---|
| Samples | 150 (50 per class) |
| Features | 4 numeric: sepal length/width, petal length/width (cm) |
| Classes | `setosa`, `versicolor`, `virginica` |
| Missing values | None |
| License | Public domain (CC BY 4.0 on UCI) |

The dataset ships in `data/iris.csv` with a `species` target column, so no
download is required to run anything.

**Citation.** If you use this dataset in your own work, cite:

> Fisher, R. A. (1936). The use of multiple measurements in taxonomic
> problems. *Annals of Eugenics*, 7(2), 179–188.
> <https://doi.org/10.1111/j.1469-1809.1936.tb02137.x>

---

## Results

Measured on this repository with the committed defaults
(`--cv 5 --repeats 5 --seed 42`, 25 folds per model). Reproduce with
`python main.py`.

### Classifier benchmark

Mean accuracy across 25 cross-validation folds, with the standard deviation
across folds:

| Model | Mean accuracy | Std. dev. | Train accuracy |
|---|---|---|---|
| SVC (RBF) | 0.9560 | 0.0419 | 0.9867 |
| RandomForest | 0.9547 | 0.0351 | 1.0000 |
| LogisticRegression | 0.9533 | 0.0377 | 0.9733 |
| KNN (k=5) | 0.9520 | 0.0299 | 0.9533 |
| **DecisionTree** | **0.9387** | **0.0418** | 1.0000 |
| Dummy (majority class) | 0.3333 | 0.0000 | 0.3333 |

**What this shows.** The four non-tree models are statistically
indistinguishable from one another — their spreads overlap heavily. The
decision tree sits slightly below them (≈1.7 percentage points), and it is
the only model besides the dummy that fits the training set perfectly
(train accuracy 1.0000 versus test accuracy 0.9387), which is the classic
signature of overfitting on a small dataset. The dummy classifier's 0.3333
is the majority-class floor: anything at or near that level is learning
nothing.

### Baseline vs. tuned decision tree

| Configuration | Evaluation | Accuracy |
|---|---|---|
| Baseline (`max_depth=2`, `min_samples_split=10`) | held-out test split | 0.9333 |
| Tuned (`max_depth=3`, `min_samples_split=2`, `criterion=gini`, `max_features=sqrt`) | 5×3 repeated stratified CV | 0.9633 ± 0.0360 |
| Tuned | held-out test split | 0.9333 |

The tuned tree scores higher under cross-validation (0.9633) than the
baseline does on its single test split (0.9333), yet both report 0.9333 on
that one split. This is the point of the comparison: **a single split cannot
distinguish them**, while 25 folds can. The tuned tree's `± 0.0360` spread
also shows why the baseline's apparently identical score was never evidence
of equivalence.

> Note the asymmetry between the two numbers for the tuned model. The
> cross-validated figure (0.9633) is the honest estimate of generalisation;
> the single-split figure (0.9333) is one sample from a distribution and
> happens to land lower.

---

## Installation

Requires Python 3.9 or newer (3.11+ recommended).

```bash
git clone https://github.com/ZajacMo/Iris-Classification-with-Decision-Tree.git
cd Iris-Classification-with-Decision-Tree

python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows
.venv\Scripts\activate

pip install -r requirements.txt
```

---

## Quickstart

```bash
# Full run: baseline + tuned tree + 6-model benchmark
python main.py

# Fast run: reduced search grid, fewer repeats
python main.py --quick

# Custom evaluation protocol
python main.py --cv 10 --repeats 10 --seed 7

# Chinese plot labels (falls back to English if no CJK font is installed)
python main.py --lang zh

# Different dataset and output location
python main.py --data path/to/data.csv --output-dir out/
```

A run prints the dataset summary, the baseline and tuned accuracies, the
benchmark table, and a JSON summary on stdout.

---

## Command-line options

| Option | Default | Description |
|---|---|---|
| `--data` | `data/iris.csv` | Path to the CSV dataset. |
| `--seed` | `42` | Seed controlling splits and model construction. |
| `--cv` | `5` | Cross-validation folds per repetition (≥ 2). |
| `--repeats` | `5` | Number of cross-validation repetitions (≥ 1). |
| `--output-dir` | `results/` | Where artefacts are written. |
| `--n-jobs` | `1` | scikit-learn parallelism. Keep at `1` for this dataset size. |
| `--lang` | `en` | Plot label language: `en` or `zh`. |
| `--quick` | off | Reduced search grid and 2 repeats, for a fast run. |

---

## Output artefacts

Everything lands in `--output-dir` (default `results/`), which is
git-ignored — the repository stays clean and every run reproduces its own
artefacts.

| File | Contents |
|---|---|
| `base_model_metrics.txt` | Baseline tree: parameters, train/test accuracy, classification report. |
| `improved_model_metrics.txt` | Tuned tree: best parameters, cross-validated accuracy ± std, classification report. |
| `confusion_matrix.png` | Baseline tree confusion matrix. |
| `decision_tree.png` | Baseline tree diagram. |
| `feature_importance.png` | Baseline tree feature importances. |
| `improved_*.png` | The same three plots for the tuned tree. |
| `benchmark_comparison.png` | Bar chart of all models with error bars. |
| `benchmark_results.json` | Machine-readable results (see below). |

### `benchmark_results.json`

```json
{
  "models": [
    {
      "name": "DecisionTree",
      "mean_accuracy": 0.938667,
      "std_accuracy": 0.041825,
      "fold_accuracies": [1.0, 0.966667, "..."],
      "train_accuracy": 1.0,
      "fit_seconds": 0.001673
    }
  ],
  "dataset": { "n_samples": 150, "class_counts": { "...": 0 } },
  "evaluation": { "cv_folds": 5, "repeats": 5, "seed": 42, "scoring": "accuracy" },
  "tuned_decision_tree": { "best_params": {}, "cv_mean_accuracy": 0.963333 },
  "baseline_decision_tree": { "held_out_test_accuracy": 0.933333 }
}
```

Every model exposes the same keys, so the file is directly consumable by a
notebook or a downstream report. Non-finite values are written as `null`
rather than `NaN`, keeping the file valid JSON.

---

## Architecture

```
iris_classification/
├── main.py                 # CLI entry point and pipeline orchestration
├── data/
│   └── iris.csv            # UCI iris dataset (public domain)
├── src/
│   ├── __init__.py
│   ├── data_loader.py      # Loading, schema validation, stratified splitting
│   ├── model_trainer.py    # Baseline decision tree
│   ├── model_improver.py   # Grid search + cross-validated evaluation
│   ├── benchmark.py        # Multi-model comparison under one protocol
│   └── visualization.py    # Plots (English by default)
├── tests/                  # pytest suite
├── requirements.txt
└── LICENSE
```

Each module has a single responsibility and is importable on its own:

```python
from src.benchmark import run_benchmark, results_to_frame
from src.data_loader import load_and_split_data

X_train, X_test, y_train, y_test = load_and_split_data("data/iris.csv")
results = run_benchmark(X_train, y_train, cv_folds=5, n_repeats=5)
print(results_to_frame(results).to_string(index=False))
```

---

## Evaluation protocol

- **Splitting.** `train_test_split` with `stratify=y`, so every class keeps
  its 20% test share. An unstratified split on this dataset can leave
  `virginica` badly represented in the test set.
- **Model selection.** `GridSearchCV` runs inside the training split only;
  the test split is never consulted during tuning.
- **Reported metric.** The tuned model's headline number is the mean and
  standard deviation across a *repeated* stratified cross-validation
  (`RepeatedStratifiedKFold`) of the training split, not a single hold-out
  score.
- **Scaling.** Logistic regression, KNN and SVM are wrapped in a
  `StandardScaler` pipeline. Without it, sepal length (range ≈ 4–8 cm)
  would dominate the distance metric and degrade those models.
- **Baseline.** `DummyClassifier(strategy="most_frequent")` establishes the
  majority-class floor (0.3333), so the other numbers are interpretable.

---

## Reproducibility

- All randomness is seeded via `--seed` (default `42`): the train/test
  split, the cross-validation fold assignment, and model construction.
- `RepeatedStratifiedKFold` uses `random_state + 1` for the outer loop so
  the evaluation folds are independent of the search folds.
- Dependency versions are pinned in `requirements.txt`.
- Re-running `python main.py` with the same seed and options reproduces
  identical accuracies.

---

## Testing

```bash
pip install -r requirements.txt
python -m pytest -v
```

The suite covers dataset integrity (150 rows, 3 classes, 4 features, no
NaNs), stratified split correctness and disjointness, the baseline model
honouring its parameters, the tuned model not regressing against the
baseline, the benchmark producing valid JSON, and an end-to-end CLI run.

Tests use a small synthetic CSV fixture, so the whole suite finishes in
about 20 seconds and needs no network access.

CI runs the suite on **ubuntu-latest** and **windows-latest**. The Linux leg
matters: plot labels are English by default precisely so the figures render
identically on both platforms, without depending on the Windows-only
`SimHei` font. (`--lang zh` remains available and falls back gracefully
when no CJK font is installed.)

---

## Project history

Originally a two-model comparison (a shallow decision tree versus a tuned
one). It was reorganised into a benchmark with a shared evaluation
protocol, an explicit majority-class floor, and cross-platform tests.

Notable fixes along the way:

- `train_decision_tree` ignored its own `max_depth` / `min_samples_split`
  arguments and always used hard-coded values.
- The tuned model's headline accuracy came from a single hold-out split,
  which is too noisy to compare two configurations.
- Plot labels depended on `SimHei`, a Windows-only font, so figures broke
  on Linux and macOS.

---

## License

MIT — see [LICENSE](LICENSE).

The bundled dataset is public domain and carries its own provenance; see
[Dataset](#dataset).
