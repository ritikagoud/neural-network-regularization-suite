"""Learning-curve, test-summary and hyperparameter-sweep figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .experiments import BASELINE, COMBINED, EARLY_STOP, DatasetResults  # noqa: E402

TRAIN_COLOR, VAL_COLOR = "#1f77b4", "#e4572e"


def mean_curve(per_seed: dict[int, dict], key: str) -> np.ndarray:
    """Mean across seeds over the epochs that EVERY seed reached (early-stopped runs differ in length),
    so the mean never silently changes composition."""
    curves = [h[key] for h in per_seed.values()]
    return np.mean([c[:min(map(len, curves))] for c in curves], axis=0)


def _draw(ax, per_seed, key, color, label):
    """Every seed as a thin line (shows run-to-run spread) plus the across-seed mean as a thick line."""
    for h in per_seed.values():
        ax.plot(np.arange(1, len(h[key]) + 1), h[key], color=color, alpha=0.25, lw=0.8)
    mean = mean_curve(per_seed, key)
    ax.plot(np.arange(1, len(mean) + 1), mean, color=color, lw=2.2, label=label)


def learning_curves(res: DatasetResults, path: Path) -> None:
    shown = [BASELINE, res.selected["dropout"], res.selected["l2"], EARLY_STOP, COMBINED]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey=True)
    for ax, name in zip(axes.flat, shown):
        _draw(ax, res.histories[name], "train_loss", TRAIN_COLOR, "train (mean)")
        _draw(ax, res.histories[name], "val_loss", VAL_COLOR, "validation (mean)")
        best = res.table.loc[res.table.variant == name, "best_epoch"].mean()
        ax.axvline(best, color="grey", ls="--", lw=1, label=f"mean best epoch ({best:.0f})")
        ax.set_title(name)
        ax.set_yscale("log")
        ax.set_xlabel("epoch")
        ax.legend(fontsize=8)
    overlay = axes.flat[5]
    for name in shown:
        mean = mean_curve(res.histories[name], "val_loss")
        overlay.plot(np.arange(1, len(mean) + 1), mean, label=name, lw=1.6)
    overlay.set_title("Mean validation loss, all variants")
    overlay.set_xscale("log")
    overlay.set_xlabel("epoch (log scale)")
    overlay.legend(fontsize=7)
    axes[0, 0].set_ylabel("cross-entropy (log scale)")
    axes[1, 0].set_ylabel("cross-entropy (log scale)")
    fig.suptitle(f"Learning curves: {res.dataset} (thin = individual seeds, thick = mean over "
                 f"{len(res.histories[BASELINE])} seeds)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def test_summary(res: DatasetResults, path: Path, winner: str) -> None:
    order = list(res.table["variant"].unique())
    grouped = res.table.groupby("variant")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, metric, label in zip(axes, ("test_loss", "test_acc"), ("Test cross-entropy (lower is better)",
                                                                   "Test accuracy (higher is better)")):
        mean = grouped[metric].mean().reindex(order)
        std = grouped[metric].std().reindex(order)
        bars = ax.bar(range(len(order)), mean, yerr=std, capsize=4, color="#7aa6c2")
        for bar, name in zip(bars, order):
            if name == winner:
                bar.set_color("#2a9d8f")
            if name == BASELINE:
                bar.set_color("#9a9a9a")
        ax.set_xticks(range(len(order)), order, rotation=30, ha="right", fontsize=8)
        ax.set_title(label)
        if metric == "test_acc":
            ax.set_ylim(max(0, (mean - std).min() - 0.03), 1.0)
    fig.suptitle(f"Test-set comparison: {res.dataset}  (grey = baseline, green = chosen on validation loss)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def sweeps(res: DatasetResults, path: Path) -> None:
    """Final validation loss vs. each regulariser's strength (single regulariser, no early stopping)."""
    t = res.table
    per_variant = t.groupby(["variant", "dropout", "weight_decay", "early_stopping"])["val_loss"].agg(["mean", "std"]).reset_index()
    plain = per_variant[~per_variant.early_stopping]
    base_mean = plain[(plain.dropout == 0) & (plain.weight_decay == 0)]["mean"].iloc[0]
    panels = (("dropout", plain[(plain.weight_decay == 0) & (plain.dropout > 0)], "Dropout rate", False),
              ("weight_decay", plain[(plain.dropout == 0) & (plain.weight_decay > 0)], "L2 weight decay", True))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (column, rows, title, logx) in zip(axes, panels):
        rows = rows.sort_values(column)
        ax.errorbar(rows[column], rows["mean"], yerr=rows["std"], marker="o", capsize=4, label="regularised")
        ax.axhline(base_mean, color="grey", ls="--", label="baseline (no regularisation)")
        ax.set_xscale("log" if logx else "linear")
        ax.set_xlabel(title)
        ax.set_ylabel("final validation loss")
        ax.legend(fontsize=8)
    fig.suptitle(f"Hyperparameter sweeps on validation loss: {res.dataset}")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
