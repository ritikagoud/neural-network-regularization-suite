# Model Validation Suite with Regularization Experiments

Trains a neural network on a small dataset, **diagnoses overfitting from learning curves**, applies
**dropout, L2 weight decay and early stopping** (alone and combined), and compares every variant on a
held-out test set with a generated report. The network (backprop, Adam, dropout, L2) is implemented from
scratch in NumPy and verified against finite-difference gradients, so the whole suite is dependency-light
and runs on a laptop CPU in a few minutes.

**Read the results first:** [`results/REPORT.md`](results/REPORT.md) (tables, paired statistics, findings) and the
figures in `results/<dataset>/`.

## Run
```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v                       # 18 tests
python -m regsuite --dataset breast_cancer noisy_synthetic     # full experiment (~4 min per dataset)
python -m regsuite --dataset digits --quick                    # smoke test (2 seeds, 60 epochs)
python -m regsuite --dataset csv --csv my.csv --target label   # your own dataset
python -m regsuite --dataset breast_cancer --report-only       # rebuild plots + report from saved results
```

## Requirements → where they are met
| Requirement | Implementation |
|---|---|
| Load, preprocess, split train/val/test | `data.py`: stratified 60/20/20, scaler fitted on **train only**; built-in datasets or any CSV |
| Baseline + loss curves | `train.py` records train/validation loss and accuracy every epoch (evaluation mode, no penalty term, so curves are comparable across variants) |
| ≥2 regularisers | `nn.py`: inverted **dropout**, **L2** (coupled with Adam, weights only); `train.py`: **early stopping** with best-weight restore; plus a **combined** model |
| Hyperparameter tuning | `experiments.py`: grid over dropout rate and L2 strength, **chosen on validation loss only** |
| Learning-curve plots | `plots.py`: per-variant train vs. validation curves (all seeds + mean), overlay, hyperparameter sweeps |
| Test evaluation + report | `metrics.py` (loss, accuracy, macro-F1, AUC), `report.py` generates `REPORT.md` from the saved results |

## Validation framework
* **Datasets:** `breast_cancer` (real, 569 samples) and `noisy_synthetic` (800 samples, 40 features, 15% label noise: a stress test where regularisation matters). `digits` and custom CSVs are also supported.
* **Repeated holdout:** every variant is trained on the same 5 splits/initialisations, so differences are measured **paired by seed** (mean difference, 95% t-interval, p-value) instead of eyeballing noisy bar charts.
* **Diagnostics generated automatically:** epoch of minimum validation loss, final-vs-minimum validation loss, generalisation gap, grid-edge warnings (best hyperparameter on the boundary of the search grid) and **underfitting detection** (training loss at chance level means the model is over-regularised).


## Layout
```
regsuite/  data.py  nn.py  train.py  metrics.py  experiments.py  plots.py  report.py  __main__.py
tests/     test_suite.py       # gradients, dropout/L2/early-stopping behaviour, no-leakage, reproducibility, pipeline
results/   REPORT.md  <dataset>/{learning_curves,test_summary,sweeps}.png  results.csv  histories.json
```

## Notes and limitations
* NumPy implementation: chosen for transparency and zero heavy dependencies; the same experiment translates directly to PyTorch/Keras (`Dropout`, `weight_decay`, `EarlyStopping`).
* L2 here is classic coupled L2 inside Adam (not decoupled AdamW).
* Few seeds and small datasets mean limited statistical power; the report states this next to each conclusion.
