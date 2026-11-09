"""Plotting helpers.

All text is English by default so the figures render identically on every
platform. Chinese labels remain available through the ``lang="zh"`` option,
which is only applied when a CJK-capable font is actually installed - the
default path never depends on a Windows-only font being present.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional, Sequence

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend: safe on headless CI.
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.tree import plot_tree

#: Fonts that can render Chinese glyphs, in order of preference.
CJK_FONT_CANDIDATES: Sequence[str] = (
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Micro Hei",
    "SimHei",
    "Microsoft YaHei",
    "PingFang SC",
)

LABELS = {
    "en": {
        "cm_title": "Confusion matrix",
        "cm_xlabel": "Predicted label",
        "cm_ylabel": "True label",
        "fi_title": "Feature importance",
        "fi_xlabel": "Importance score",
        "fi_ylabel": "Feature",
        "bench_title": "Classifier accuracy under repeated stratified CV",
        "bench_xlabel": "Mean accuracy",
        "bench_ylabel": "Classifier",
    },
    "zh": {
        "cm_title": "混淆矩阵",
        "cm_xlabel": "预测标签",
        "cm_ylabel": "真实标签",
        "fi_title": "特征重要性",
        "fi_xlabel": "重要性分数",
        "fi_ylabel": "特征名称",
        "bench_title": "重复分层交叉验证下的分类器准确率",
        "bench_xlabel": "平均准确率",
        "bench_ylabel": "分类器",
    },
}


def _available_cjk_font() -> Optional[str]:
    """Return the first installed CJK-capable font, if any.

    Returns:
        The font family name, or ``None`` when no candidate is installed.
    """
    from matplotlib import font_manager

    installed = {f.name for f in font_manager.fontManager.ttflist}
    for candidate in CJK_FONT_CANDIDATES:
        if candidate in installed:
            return candidate
    return None


def configure_fonts(lang: str = "en") -> None:
    """Configure matplotlib fonts for the requested language.

    For ``lang="zh"`` the Chinese font is applied only when one is
    installed; otherwise the call silently falls back to the default font so
    the script never fails on a machine without CJK fonts.

    Args:
        lang: ``"en"`` (default) or ``"zh"``.
    """
    plt.rcParams["axes.unicode_minus"] = False

    if lang != "zh":
        return

    font = _available_cjk_font()
    if font is None:
        warnings.warn(
            "No CJK-capable font found; Chinese labels may not render. "
            "Install e.g. 'fonts-noto-cjk' or use lang='en'.",
            RuntimeWarning,
            stacklevel=2,
        )
        return
    plt.rcParams["font.sans-serif"] = [font, "DejaVu Sans"]


def _text(lang: str, key: str) -> str:
    """Look up a localised label.

    Args:
        lang: Language key.
        key: Label name.

    Returns:
        The label text.
    """
    return LABELS.get(lang, LABELS["en"])[key]


def plot_confusion_matrix(
    y_true,
    y_pred,
    class_names,
    save_path: str | Path,
    lang: str = "en",
) -> str:
    """Render and save a confusion matrix.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        class_names: Ordered class labels.
        save_path: Destination path for the PNG file.
        lang: ``"en"`` or ``"zh"`` for the axis labels.

    Returns:
        The path of the written file.
    """
    configure_fonts(lang)

    matrix = confusion_matrix(y_true, y_pred, labels=class_names)
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=class_names)

    figure, axis = plt.subplots(figsize=(6, 5))
    display.plot(ax=axis, cmap=plt.cm.Blues, colorbar=False)
    axis.set_title(_text(lang, "cm_title"))
    axis.set_xlabel(_text(lang, "cm_xlabel"))
    axis.set_ylabel(_text(lang, "cm_ylabel"))
    figure.tight_layout()

    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return str(path)


def plot_decision_tree(
    model,
    feature_names,
    class_names,
    save_path: str | Path,
    lang: str = "en",
) -> str:
    """Render and save a decision tree diagram.

    Args:
        model: A fitted decision tree.
        feature_names: Feature names in column order.
        class_names: Ordered class labels.
        save_path: Destination path; ``.png`` is appended if absent.
        lang: ``"en"`` or ``"zh"`` for the axis labels.

    Returns:
        The path of the written file.
    """
    configure_fonts(lang)

    figure, axis = plt.subplots(figsize=(20, 10))
    plot_tree(
        model,
        feature_names=list(feature_names),
        class_names=[str(c) for c in class_names],
        filled=True,
        rounded=True,
        fontsize=10,
        ax=axis,
    )
    figure.tight_layout()

    path = Path(save_path)
    if path.suffix == "":
        path = path.with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return str(path)


def plot_feature_importance(
    model,
    feature_names,
    save_path: str | Path,
    lang: str = "en",
) -> str:
    """Render and save a feature-importance bar chart.

    Args:
        model: A fitted estimator exposing ``feature_importances_``.
        feature_names: Feature names in column order.
        save_path: Destination path for the PNG file.
        lang: ``"en"`` or ``"zh"`` for the axis labels.

    Returns:
        The path of the written file.
    """
    configure_fonts(lang)

    importance = model.feature_importances_
    order = importance.argsort()[::-1]
    names = [str(feature_names[i]) for i in order]

    figure, axis = plt.subplots(figsize=(10, 6))
    sns.barplot(
        x=importance[order],
        y=names,
        ax=axis,
        color=sns.color_palette()[0],
    )
    axis.set_title(_text(lang, "fi_title"))
    axis.set_xlabel(_text(lang, "fi_xlabel"))
    axis.set_ylabel(_text(lang, "fi_ylabel"))
    figure.tight_layout()

    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return str(path)


def plot_benchmark_comparison(
    results,
    save_path: str | Path,
    lang: str = "en",
) -> str:
    """Render a benchmark comparison chart with error bars.

    Args:
        results: A sequence of objects exposing ``name``,
            ``mean_accuracy`` and ``std_accuracy``.
        save_path: Destination path for the PNG file.
        lang: ``"en"`` or ``"zh"`` for the axis labels.

    Returns:
        The path of the written file.
    """
    configure_fonts(lang)

    names = [r.name for r in results]
    means = [r.mean_accuracy for r in results]
    stds = [r.std_accuracy for r in results]

    figure, axis = plt.subplots(figsize=(10, 6))
    axis.bar(names, means, yerr=stds, capsize=4, color=sns.color_palette()[0])
    axis.set_ylim(0, 1.05)
    axis.set_title(_text(lang, "bench_title"))
    axis.set_xlabel(_text(lang, "bench_xlabel"))
    axis.set_ylabel(_text(lang, "bench_ylabel"))
    axis.grid(axis="y", alpha=0.3, linestyle="--")
    figure.tight_layout()

    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return str(path)


__all__ = [
    "CJK_FONT_CANDIDATES",
    "LABELS",
    "configure_fonts",
    "plot_benchmark_comparison",
    "plot_confusion_matrix",
    "plot_decision_tree",
    "plot_feature_importance",
]
