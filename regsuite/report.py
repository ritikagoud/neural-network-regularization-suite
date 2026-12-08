"""Generate an analysis report from saved experiment results."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

from .experiments import BASELINE, COMBINED, EARLY_STOP, DatasetResults

ALPHA = 0.05


def pm(series: pd.Series, digits: int = 3) -> str:
    return f"{series.mean():.{digits}f} ± {series.std():.{digits}f}"


def fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def p_phrase(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def validation_winner(table: pd.DataFrame) -> str:
    """Select only by mean validation loss, never by test metrics."""
    return table.groupby("variant")["val_loss"].mean().idxmin()


def paired_vs_baseline(table: pd.DataFrame, variant: str, metric: str) -> dict[str, float]:
    """Paired seed-level difference, 95% confidence interval and t-test p-value."""
    wide = table.pivot(index="seed", columns="variant", values=metric)
    diff = (wide[variant] - wide[BASELINE]).to_numpy()
    n, mean = len(diff), diff.mean()
    if n < 2 or diff.std(ddof=1) == 0:
        return {"mean": mean, "lo": mean, "hi": mean, "p": 1.0}
    se = diff.std(ddof=1) / np.sqrt(n)
    half = stats.t.ppf(0.975, n - 1) * se
    return {"mean": mean, "lo": mean - half, "hi": mean + half,
            "p": stats.ttest_1samp(diff, 0.0).pvalue}


def _diagnosis(table: pd.DataFrame) -> tuple[list[str], bool]:
    base = table[table.variant == BASELINE]
    ratio = (base["val_loss"] / base["min_val_loss"]).mean()
    overfit = ratio > 1.10
    lines = [
        f"- Validation loss is lowest at epoch **{base.best_epoch.mean():.0f}** (mean over seeds) at "
        f"**{base.min_val_loss.mean():.3f}**, but final validation loss is **{base.val_loss.mean():.3f}** "
        f"({(ratio - 1) * 100:+.0f}% vs. minimum), while train loss falls to **{base.train_loss.mean():.4f}**.",
        f"- Generalisation gap (validation − training loss) at end: "
        f"**{(base.val_loss - base.train_loss).mean():.3f}**.",
        f"- Verdict: **{'overfitting is clearly present' if overfit else 'only mild overfitting'}**.",
    ]
    return lines, overfit


def _results_table(table: pd.DataFrame, winner: str) -> list[str]:
    lines = [
        "| Variant | Train loss | Val loss | Gap | Test loss | Test acc | Test F1 | Test AUC | Epochs run |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name in table["variant"].unique():
        g = table[table.variant == name]
        star = " ✅" if name == winner else ""
        lines.append(
            f"| {name}{star} | {pm(g.train_loss, 4)} | {pm(g.val_loss)} | "
            f"{pm(g.val_loss - g.train_loss)} | {pm(g.test_loss)} | {pm(g.test_acc)} | "
            f"{pm(g.test_f1)} | {pm(g.test_auc)} | {g.epochs_run.mean():.0f} |"
        )
    return lines


def _paired_table(table: pd.DataFrame) -> tuple[list[str], dict[str, dict]]:
    lines = [
        "| Variant | Δ test loss vs baseline (95% CI) | p-value | Δ test accuracy |",
        "|---|---|---|---|",
    ]
    out = {}
    for name in table["variant"].unique():
        if name == BASELINE:
            continue
        loss = paired_vs_baseline(table, name, "test_loss")
        acc = paired_vs_baseline(table, name, "test_acc")
        out[name] = loss
        lines.append(
            f"| {name} | {loss['mean']:+.3f} [{loss['lo']:+.3f}, {loss['hi']:+.3f}] | "
            f"{fmt_p(loss['p'])} | {acc['mean']:+.3f} |"
        )
    return lines, out


def collapsed_variants(res: DatasetResults) -> list[str]:
    """Detect heavy underfitting when train loss approaches chance-level cross entropy."""
    chance = np.log(res.n_classes)
    train = res.table.groupby("variant")["train_loss"].mean()
    return [name for name, loss in train.items() if loss >= 0.9 * chance]


def _combination_finding(res: DatasetResults, collapsed: list[str]) -> str:
    singles = [res.selected["dropout"], res.selected["l2"], EARLY_STOP]
    mean = res.table.groupby("variant")[["val_loss", "test_loss"]].mean()
    eligible = [name for name in singles if name not in collapsed]
    if not eligible:
        return "- All single regularizers underfit at the tried settings; retry a smaller strength."
    best_single = mean.loc[eligible, "val_loss"].idxmin()
    combo, single = mean.loc[COMBINED, "test_loss"], mean.loc[best_single, "test_loss"]
    if combo < single:
        return (
            f"- Combining regularisers helped: test loss {combo:.3f} vs. "
            f"{single:.3f} for best single technique (`{best_single}`)."
        )
    return (
        f"- Combining the individually tuned regularisers did **not** beat "
        f"the best single technique (`{best_single}`): test loss {combo:.3f} vs. "
        f"{single:.3f}. Re-tune combinations jointly rather than stacking settings blindly."
    )


def _edge_warnings(res: DatasetResults) -> list[str]:
    warnings = []
    for key, column, grid, label in (
        ("dropout", "dropout", res.settings["dropout_grid"], "dropout rate"),
        ("l2", "weight_decay", res.settings["l2_grid"], "L2 weight decay"),
    ):
        value = res.table.loc[res.table.variant == res.selected[key], column].iloc[0]
        if value in (min(grid), max(grid)):
            warnings.append(
                f"- ⚠️ Best {label} ({value:g}) lies at the edge of grid {tuple(grid)}; "
                "wider tuning may improve the result."
            )
    return warnings


def dataset_section(res: DatasetResults) -> str:
    table, winner = res.table, validation_winner(res.table)
    n_seeds = table.seed.nunique()
    diag, _ = _diagnosis(table)
    paired_lines, paired = _paired_table(table)
    collapsed = collapsed_variants(res)
    sig_better = [n for n, d in paired.items()
                  if d["p"] < ALPHA and d["mean"] < 0 and n not in collapsed]
    sig_worse = [n for n, d in paired.items() if d["p"] < ALPHA and d["mean"] > 0]
    eligible = table[~table.variant.isin(collapsed)]
    test_best = eligible.groupby("variant")["test_loss"].mean().idxmin()
    w_loss = paired_vs_baseline(table, winner, "test_loss") if winner != BASELINE else None

    findings = [f"- **Chosen on validation loss:** `{winner}`" + (
        f" — test loss {w_loss['mean']:+.3f} vs. baseline "
        f"(95% CI [{w_loss['lo']:+.3f}, {w_loss['hi']:+.3f}], "
        f"{p_phrase(w_loss['p'])})." if w_loss else " (the baseline)."
    )]
    findings.append(
        "- **Significantly lower test loss than baseline (p < 0.05):** "
        + (", ".join(f"`{n}`" for n in sig_better) if sig_better else "none") + "."
    )
    if collapsed:
        findings.append(
            f"- ⚠️ **Over-regularised (underfitting):** training loss is close to "
            f"chance level (ln {res.n_classes} = {np.log(res.n_classes):.3f}) for "
            + ", ".join(f"`{n}`" for n in collapsed) + "."
        )
    if sig_worse:
        findings.append(
            "- **Significantly worse than baseline:** "
            + ", ".join(f"`{n}`" for n in sig_worse) + "."
        )
    findings.append(
        f"- Lowest mean *test* loss: `{test_best}`"
        + ("; matches validation-based choice." if test_best == winner
           else f"; differs from validation-based choice (`{winner}`).")
    )
    acc = eligible.groupby("variant")["test_acc"]
    spread, noise = acc.mean().max() - acc.mean().min(), acc.std().mean()
    findings.append(
        f"- Test accuracy spans {acc.mean().min():.3f}–{acc.mean().max():.3f}; "
        f"average seed-to-seed std is {noise:.3f}. "
        + ("Accuracy changes are modest compared with variation."
           if spread <= 2 * noise else "Accuracy is meaningfully affected.")
    )
    findings.append(_combination_finding(res, collapsed))
    findings.extend(_edge_warnings(res))
    return "\n".join([
        f"## Dataset: `{res.dataset}`", "",
        f"Split (train / val / test): {res.split_sizes['train']} / "
        f"{res.split_sizes['val']} / {res.split_sizes['test']} samples; "
        f"**{n_seeds} seeds**.", "",
        "### 1. Diagnosing overfitting in the baseline", *diag, "",
        f"![learning curves]({res.dataset}/learning_curves.png)", "",
        "### 2. Results (mean ± std; ✅ = validation winner)",
        *_results_table(table, winner), "",
        f"![test summary]({res.dataset}/test_summary.png)", "",
        "### 3. Paired comparison against baseline",
        *paired_lines, "",
        f"![sweeps]({res.dataset}/sweeps.png)", "",
        "### 4. Findings", *findings, "",
        f"Hyperparameters selected on validation loss: "
        f"{res.selected['dropout']}, {res.selected['l2']}.", "",
    ])


METHOD = """## Experimental protocol
- **Model:** MLP `{hidden}` with ReLU, softmax cross-entropy, He initialization,
  Adam (lr {lr}), batch size {bs}, up to {epochs} epochs; implemented in NumPy.
- **Regularisers:** inverted dropout; L2 weight decay on weights; early stopping
  with patience {patience} and best-weight restoration; combined experiment.
- **Fair curves:** training and validation loss in evaluation mode (dropout off).
- **No leakage:** stratified 60/20/20 split; scaler fitted only on training;
  parameters selected using validation loss and test evaluated independently.
- **Robustness:** {n_seeds} splits/initialisations for each variant.
"""

LIMITS = """## Limitations
- Small datasets and {n_seeds} seeds yield limited statistical power.
- Early stopping selects an epoch on validation data; test is the unbiased check.
- Small coarse grids may not generalize to other architectures and learning rates.
"""


def build_report(results: list[DatasetResults], out_path: Path) -> None:
    s = results[0].settings
    header = "# Regularization Experiments: Validation Suite Report\n\n" + METHOD.format(
        hidden=tuple(s["hidden"]), lr=s["lr"], bs=s["batch_size"],
        epochs=s["epochs"], patience=s["patience"], n_seeds=s["n_seeds"]
    )
    body = "\n".join(dataset_section(r) for r in results)
    out_path.write_text(header + "\n" + body + "\n" +
                        LIMITS.format(n_seeds=s["n_seeds"]))
