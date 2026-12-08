# Regularization Experiments: Validation Suite Report

## Experimental protocol

- **Model:** NumPy MLP with 256 and 256 hidden units, ReLU, softmax cross-entropy, He initialization and Adam (learning rate 0.001).
- **Data:** stratified training/validation/test split of 60/20/20; standardization is fitted only on the training data.
- **Experiments:** baseline, four dropout rates (0.1, 0.3, 0.5, 0.7), four L2 strengths (0.001, 0.01, 0.1, 0.3), early stopping (patience 15), and a combined variant.
- **Robustness:** five random seeds, with hyperparameters selected on validation loss rather than test results.
- **Metrics:** test cross-entropy, accuracy, macro-F1 and ROC AUC.

## Breast cancer classification

- Samples: **341 train / 114 validation / 114 test**.
- The baseline overfits: mean final training loss approaches zero while mean validation loss reaches **0.159**.
- The validation-selected **dropout + L2 + early stopping** variant improves mean validation loss to **0.045**, compared with **0.159** for baseline.

| Variant | Mean test loss | Mean test accuracy | Mean test F1 | Mean test AUC |
|---|---:|---:|---:|---:|
| Baseline | 0.170 | 0.968 | 0.966 | 0.996 |
| Dropout p=0.7 | 0.102 | 0.977 | 0.975 | 0.997 |
| L2 wd=0.01 | 0.076 | 0.972 | 0.970 | 0.996 |
| Early stopping | 0.082 | 0.970 | 0.968 | 0.995 |
| Dropout + L2 + early stopping | **0.068** | 0.975 | 0.973 | 0.996 |

The combined variant's paired improvement in test loss relative to baseline is **-0.102** (95% CI [-0.193, -0.011], p=0.036).

## Noisy synthetic classification

- Samples: **480 train / 160 validation / 160 test**.
- The baseline's mean test loss is **1.212**, and mean test accuracy is **0.775**.
- **L2 wd=0.1** wins validation-based selection, reducing mean test loss by **0.730** relative to baseline (95% CI [-0.952, -0.507], p<0.001).
- The combined variant's mean test loss is **0.591** and mean test accuracy is **0.701**; combining regularizers does not automatically produce the best model.

## Findings

1. Tracking both training and validation losses exposes overfitting; training accuracy alone is misleading.
2. Dropout, L2 weight decay and early stopping can improve generalization, but their effectiveness depends on the dataset.
3. Select hyperparameters on validation loss to avoid selecting the model based on its test performance.
4. Stacking regularizers requires joint tuning; strong regularization can cause underfitting.
5. Statistical comparisons across the same seeds help distinguish practical improvements from random variation.

## Limitations

These experiments use small datasets, five random seeds and coarse tuning grids. Results may change with other architectures or hyperparameters. The source ZIP also includes complete per-seed results and plots, which can be reproduced using `python -m regsuite --dataset breast_cancer noisy_synthetic --out results`.
