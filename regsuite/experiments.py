"""Experiment protocol: variant grid, multi-seed runs, validation-only hyperparameter selection."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from .data import Split, load_raw, make_split
from .metrics import test_metrics
from .train import TrainConfig, train

BASELINE, EARLY_STOP, COMBINED = "baseline", "early stopping", "dropout + L2 + early stopping"


@dataclass(frozen=True)
class Settings:
    hidden: tuple[int, ...] = (256, 256)      # deliberately over-parameterised to expose overfitting
    lr: float = 1e-3
    epochs: int = 200
    batch_size: int = 32
    patience: int = 15
    n_seeds: int = 5
    dropout_grid: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7)
    l2_grid: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 3e-1)


@dataclass
class DatasetResults:
    dataset: str
    table: pd.DataFrame                       # one row per (variant, seed)
    histories: dict[str, dict[int, dict]]     # variant -> seed -> learning curves
    selected: dict[str, str]                  # hyperparameter winners chosen on validation loss
    settings: dict
    split_sizes: dict[str, int]
    n_classes: int = 2


def dropout_name(p: float) -> str:
    return f"dropout p={p:g}"


def l2_name(wd: float) -> str:
    return f"L2 wd={wd:g}"


def grid_variants(s: Settings) -> dict[str, TrainConfig]:
    base = TrainConfig(hidden=s.hidden, lr=s.lr, epochs=s.epochs, batch_size=s.batch_size)
    variants = {BASELINE: base}
    variants.update({dropout_name(p): replace(base, dropout=p) for p in s.dropout_grid})
    variants.update({l2_name(wd): replace(base, weight_decay=wd) for wd in s.l2_grid})
    variants[EARLY_STOP] = replace(base, patience=s.patience)
    return variants


def _run_variant(name: str, cfg: TrainConfig, splits: dict[int, Split], rows: list, histories: dict) -> None:
    histories[name] = {}
    for seed, split in splits.items():
        model, h = train(split, cfg, seed)
        histories[name][seed] = {k: getattr(h, k) for k in ("train_loss", "val_loss", "train_acc", "val_acc")}
        rows.append({"variant": name, "seed": seed, "dropout": cfg.dropout, "weight_decay": cfg.weight_decay,
                     "early_stopping": cfg.patience is not None, "epochs_run": h.epochs_run,
                     "best_epoch": h.best_epoch, "min_val_loss": min(h.val_loss),
                     "train_loss": h.train_loss[h.final_epoch - 1], "val_loss": h.val_loss[h.final_epoch - 1],
                     "val_acc": h.val_acc[h.final_epoch - 1],
                     **test_metrics(model, split.X_test, split.y_test)})


def run_dataset(name: str, settings: Settings, csv_path: Optional[str] = None, target: Optional[str] = None,
                log: Callable[[str], None] = print) -> DatasetResults:
    X, y = load_raw(name, csv_path, target)
    splits = {seed: make_split(X, y, seed) for seed in range(settings.n_seeds)}
    first = splits[0]
    sizes = {"train": len(first.y_train), "val": len(first.y_val), "test": len(first.y_test)}
    rows: list[dict] = []
    histories: dict[str, dict[int, dict]] = {}

    for variant, cfg in grid_variants(settings).items():
        log(f"[{name}] {variant}")
        _run_variant(variant, cfg, splits, rows, histories)

    # Hyperparameters are chosen on mean validation loss only; the test set is never used for selection.
    table = pd.DataFrame(rows)
    mean_val = table.groupby("variant")["val_loss"].mean()
    best_rate = min(settings.dropout_grid, key=lambda p: mean_val[dropout_name(p)])
    best_wd_value = min(settings.l2_grid, key=lambda w: mean_val[l2_name(w)])
    best_p, best_wd = dropout_name(best_rate), l2_name(best_wd_value)
    selected = {"dropout": best_p, "l2": best_wd}

    combined = replace(grid_variants(settings)[BASELINE], dropout=best_rate,
                       weight_decay=best_wd_value, patience=settings.patience)
    log(f"[{name}] {COMBINED} ({best_p}, {best_wd})")
    _run_variant(COMBINED, combined, splits, rows, histories)

    return DatasetResults(name, pd.DataFrame(rows), histories, selected, asdict(settings), sizes, first.n_classes)


# ---------- persistence (so plots/report can be rebuilt without retraining) ----------
def save(results: DatasetResults, out_dir: Path) -> None:
    folder = out_dir / results.dataset
    folder.mkdir(parents=True, exist_ok=True)
    results.table.to_csv(folder / "results.csv", index=False)
    (folder / "meta.json").write_text(json.dumps(
        {"selected": results.selected, "settings": results.settings, "split_sizes": results.split_sizes,
         "n_classes": results.n_classes}, indent=2))
    (folder / "histories.json").write_text(json.dumps(results.histories))


def load(dataset: str, out_dir: Path) -> DatasetResults:
    folder = out_dir / dataset
    meta = json.loads((folder / "meta.json").read_text())
    histories = {v: {int(s): h for s, h in per_seed.items()}
                 for v, per_seed in json.loads((folder / "histories.json").read_text()).items()}
    return DatasetResults(dataset, pd.read_csv(folder / "results.csv"), histories,
                          meta["selected"], meta["settings"], meta["split_sizes"], meta["n_classes"])
