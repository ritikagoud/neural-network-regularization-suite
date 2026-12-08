"""CLI.

  python -m regsuite --dataset breast_cancer noisy_synthetic        # full run (~5 min per dataset)
  python -m regsuite --dataset digits --quick                        # smoke test
  python -m regsuite --dataset csv --csv my.csv --target label       # your own dataset
  python -m regsuite --dataset breast_cancer --report-only           # rebuild plots/report from saved results
"""
from __future__ import annotations

import argparse
from pathlib import Path

from . import experiments, plots, report
from .experiments import Settings


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dataset", nargs="+", default=["breast_cancer"],
                    help="breast_cancer | noisy_synthetic | digits | csv")
    ap.add_argument("--csv")
    ap.add_argument("--target")
    ap.add_argument("--seeds", type=int, default=Settings.n_seeds)
    ap.add_argument("--epochs", type=int, default=Settings.epochs)
    ap.add_argument("--patience", type=int, default=Settings.patience)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--quick", action="store_true", help="2 seeds, 60 epochs")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args(argv)

    settings = Settings(n_seeds=2 if args.quick else args.seeds, epochs=60 if args.quick else args.epochs,
                        patience=args.patience)
    args.out.mkdir(parents=True, exist_ok=True)
    loaded = []
    for name in args.dataset:
        if not args.report_only:
            experiments.save(experiments.run_dataset(name, settings, args.csv, args.target), args.out)
        res = experiments.load(name, args.out)
        winner = report.validation_winner(res.table)
        plots.learning_curves(res, args.out / name / "learning_curves.png")
        plots.test_summary(res, args.out / name / "test_summary.png", winner)
        plots.sweeps(res, args.out / name / "sweeps.png")
        loaded.append(res)
    report.build_report(loaded, args.out / "REPORT.md")
    print(f"\nDone. Report: {args.out / 'REPORT.md'}")


if __name__ == "__main__":
    main()
