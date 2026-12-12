"""Figures for the demo: contact maps, PR curves, precision@k bars.

All figures are drawn from actual run data (the held-out test split),
never from illustrative or hand-made numbers.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .generator import Protein  # noqa: E402
from .metrics import precision_recall_curve  # noqa: E402


def scores_to_matrix(scores: np.ndarray, i_idx: np.ndarray,
                     j_idx: np.ndarray, length: int) -> np.ndarray:
    """Scatter pair scores into a symmetric (L, L) matrix (NaN elsewhere)."""
    matrix = np.full((length, length), np.nan)
    matrix[i_idx, j_idx] = scores
    matrix[j_idx, i_idx] = scores
    return matrix


def plot_contact_maps(protein: Protein, predicted: np.ndarray,
                      i_idx: np.ndarray, j_idx: np.ndarray,
                      path: str | Path) -> Path:
    """True vs predicted contact map for one test protein, side by side."""
    length = protein.length
    predicted_matrix = scores_to_matrix(predicted, i_idx, j_idx, length)
    true_matrix = np.where(
        np.abs(np.arange(length)[:, None] - np.arange(length)[None, :])
        >= protein.config.min_separation,
        protein.contact_map.astype(float), np.nan)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    axes[0].imshow(true_matrix, cmap="Greys", vmin=0, vmax=1,
                   interpolation="nearest")
    axes[0].set_title(f"True contact map (synthetic, L={length}, "
                      f"{protein.n_contacts} contacts)")
    image = axes[1].imshow(predicted_matrix, cmap="viridis", vmin=0, vmax=1,
                           interpolation="nearest")
    axes[1].set_title("Predicted contact scores (MLP)")
    for ax in axes:
        ax.set_xlabel("Residue j")
        ax.set_ylabel("Residue i")
    fig.colorbar(image, ax=axes[1], shrink=0.85, label="Predicted score")
    fig.suptitle("Held-out test protein: ground truth vs prediction\n"
                 "(blank band = sequence separation < 6, not scored)",
                 fontsize=11)
    path = Path(path)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_precision_recall(curves: dict[str, tuple[np.ndarray, np.ndarray]],
                          contact_rate: float, path: str | Path) -> Path:
    """Pooled precision-recall curves for model and baselines.

    ``curves`` maps a display name to ``(scores, labels)`` pooled over
    the whole test split.  The dashed line is the contact rate, i.e.
    the precision of a random ranking.
    """
    fig, ax = plt.subplots(figsize=(7.5, 5.5), constrained_layout=True)
    for name, (scores, labels) in curves.items():
        precision, recall = precision_recall_curve(scores, labels)
        ax.plot(recall, precision, linewidth=2, label=name)
    ax.axhline(contact_rate, color="grey", linestyle="--", linewidth=1,
               label=f"Random (contact rate {contact_rate:.3f})")
    ax.set_xlabel("Recall (fraction of true contacts recovered)")
    ax.set_ylabel("Precision (fraction of predictions that are contacts)")
    ax.set_title("Precision-recall on held-out test proteins (pooled pairs)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    path = Path(path)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_precision_at_k(results: dict[str, dict[str, float]],
                        path: str | Path) -> Path:
    """Grouped bars of precision@L/5, L/2 and L for each method."""
    metrics = [("precision_at_l5", "P@L/5"),
               ("precision_at_l2", "P@L/2"),
               ("precision_at_l", "P@L")]
    methods = list(results)
    x = np.arange(len(metrics))
    width = 0.8 / max(len(methods), 1)
    fig, ax = plt.subplots(figsize=(8.5, 5.5), constrained_layout=True)
    for offset, method in enumerate(methods):
        values = [results[method][key] for key, _ in metrics]
        bars = ax.bar(x + (offset - (len(methods) - 1) / 2) * width,
                      values, width=width, label=method)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.012,
                    f"{value:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics])
    ax.set_ylabel("Precision (mean over test proteins)")
    ax.set_title("Precision at top-L/5, L/2 and L predictions per protein")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    path = Path(path)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
