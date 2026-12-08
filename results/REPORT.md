# Regularization Experiments: Validation Suite Report

## Experimental protocol
- **Model:** MLP `(256, 256)` with ReLU, softmax cross-entropy, He initialization,
  Adam (lr 0.001), batch size 32, up to 200 epochs; implemented in NumPy.
- **Regularisers:** inverted dropout; L2 weight decay on weights; early stopping
  with patience 15 and best-weight restoration; combined experiment.
- **Fair curves:** training and validation loss in evaluation mode (dropout off).
- **No leakage:** stratified 60/20/20 split; scaler fitted only on training;
  parameters selected using validation loss and test evaluated independently.
- **Robustness:** 5 splits/initialisations for each variant.

## Dataset: `breast_cancer`

Split (train / val / test): 341 / 114 / 114 samples; **5 seeds**.

### 1. Diagnosing overfitting in the baseline
- Validation loss is lowest at epoch **8** (mean over seeds) at **0.051**, but final validation loss is **0.159** (+199% vs. minimum), while train loss falls to **0.0000**.
- Generalisation gap (validation − training loss) at end: **0.159**.
- Verdict: **overfitting is clearly present**.

![learning curves](breast_cancer/learning_curves.png)

### 2. Results (mean ± std; ✅ = validation winner)
| Variant | Train loss | Val loss | Gap | Test loss | Test acc | Test F1 | Test AUC | Epochs run |
|---|---|---|---|---|---|---|---|---|
| baseline | 0.0000 ± 0.0000 | 0.159 ± 0.095 | 0.159 ± 0.095 | 0.170 ± 0.088 | 0.968 ± 0.015 | 0.966 ± 0.016 | 0.996 ± 0.004 | 200 |
| dropout p=0.1 | 0.0000 ± 0.0000 | 0.129 ± 0.078 | 0.129 ± 0.078 | 0.155 ± 0.045 | 0.968 ± 0.010 | 0.966 ± 0.011 | 0.997 ± 0.002 | 200 |
| dropout p=0.3 | 0.0000 ± 0.0000 | 0.110 ± 0.085 | 0.110 ± 0.085 | 0.178 ± 0.069 | 0.970 ± 0.013 | 0.968 ± 0.014 | 0.997 ± 0.002 | 200 |
| dropout p=0.5 | 0.0001 ± 0.0000 | 0.111 ± 0.082 | 0.111 ± 0.082 | 0.162 ± 0.043 | 0.972 ± 0.010 | 0.970 ± 0.010 | 0.996 ± 0.002 | 200 |
| dropout p=0.7 | 0.0035 ± 0.0010 | 0.075 ± 0.085 | 0.072 ± 0.085 | 0.102 ± 0.030 | 0.977 ± 0.010 | 0.975 ± 0.011 | 0.997 ± 0.002 | 200 |
| L2 wd=0.001 | 0.0015 ± 0.0001 | 0.093 ± 0.045 | 0.091 ± 0.045 | 0.141 ± 0.048 | 0.963 ± 0.017 | 0.960 ± 0.018 | 0.994 ± 0.003 | 200 |
| L2 wd=0.01 | 0.0199 ± 0.0010 | 0.059 ± 0.024 | 0.039 ± 0.024 | 0.076 ± 0.011 | 0.972 ± 0.007 | 0.970 ± 0.008 | 0.996 ± 0.002 | 200 |
| L2 wd=0.1 | 0.1160 ± 0.0047 | 0.111 ± 0.012 | -0.005 ± 0.014 | 0.107 ± 0.013 | 0.974 ± 0.011 | 0.971 ± 0.012 | 0.996 ± 0.003 | 200 |
| L2 wd=0.3 | 0.2260 ± 0.0116 | 0.229 ± 0.007 | 0.003 ± 0.016 | 0.215 ± 0.019 | 0.954 ± 0.014 | 0.950 ± 0.016 | 0.992 ± 0.006 | 200 |
| early stopping | 0.0345 ± 0.0311 | 0.051 ± 0.028 | 0.016 ± 0.038 | 0.082 ± 0.047 | 0.970 ± 0.015 | 0.968 ± 0.016 | 0.995 ± 0.003 | 23 |
| dropout + L2 + early stopping ✅ | 0.0502 ± 0.0120 | 0.045 ± 0.023 | -0.005 ± 0.033 | 0.068 ± 0.021 | 0.975 ± 0.013 | 0.973 ± 0.014 | 0.996 ± 0.002 | 46 |

![test summary](breast_cancer/test_summary.png)

### 3. Paired comparison against baseline
| Variant | Δ test loss vs baseline (95% CI) | p-value | Δ test accuracy |
|---|---|---|---|
| dropout p=0.1 | -0.014 [-0.084, +0.055] | 0.593 | +0.000 |
| dropout p=0.3 | +0.009 [-0.024, +0.042] | 0.500 | +0.002 |
| dropout p=0.5 | -0.008 [-0.072, +0.055] | 0.741 | +0.004 |
| dropout p=0.7 | -0.067 [-0.143, +0.008] | 0.068 | +0.009 |
| L2 wd=0.001 | -0.028 [-0.090, +0.033] | 0.269 | -0.005 |
| L2 wd=0.01 | -0.094 [-0.192, +0.004] | 0.057 | +0.004 |
| L2 wd=0.1 | -0.063 [-0.160, +0.034] | 0.145 | +0.005 |
| L2 wd=0.3 | +0.046 [-0.042, +0.134] | 0.223 | -0.014 |
| early stopping | -0.088 [-0.151, -0.026] | 0.017 | +0.002 |
| dropout + L2 + early stopping | -0.102 [-0.193, -0.011] | 0.036 | +0.007 |

![sweeps](breast_cancer/sweeps.png)

### 4. Findings
- **Chosen on validation loss:** `dropout + L2 + early stopping` — test loss -0.102 vs. baseline (95% CI [-0.193, -0.011], p = 0.036).
- **Significantly lower test loss than baseline (p < 0.05):** `early stopping`, `dropout + L2 + early stopping`.
- Lowest mean *test* loss: `dropout + L2 + early stopping`; matches validation-based choice.
- Test accuracy spans 0.954–0.977; average seed-to-seed std is 0.012. Accuracy changes are modest compared with variation.
- Combining regularisers helped: test loss 0.068 vs. 0.082 for best single technique (`early stopping`).
- ⚠️ Best dropout rate (0.7) lies at the edge of grid (0.1, 0.3, 0.5, 0.7); wider tuning may improve the result.

Hyperparameters selected on validation loss: dropout p=0.7, L2 wd=0.01.

## Dataset: `noisy_synthetic`

Split (train / val / test): 480 / 160 / 160 samples; **5 seeds**.

### 1. Diagnosing overfitting in the baseline
- Validation loss is lowest at epoch **4** (mean over seeds) at **0.510**, but final validation loss is **1.227** (+140% vs. minimum), while train loss falls to **0.0000**.
- Generalisation gap (validation − training loss) at end: **1.227**.
- Verdict: **overfitting is clearly present**.

![learning curves](noisy_synthetic/learning_curves.png)

### 2. Results (mean ± std; ✅ = validation winner)
| Variant | Train loss | Val loss | Gap | Test loss | Test acc | Test F1 | Test AUC | Epochs run |
|---|---|---|---|---|---|---|---|---|
| baseline | 0.0000 ± 0.0000 | 1.227 ± 0.233 | 1.227 ± 0.233 | 1.212 ± 0.175 | 0.775 ± 0.019 | 0.775 ± 0.019 | 0.858 ± 0.016 | 200 |
| dropout p=0.1 | 0.0004 ± 0.0007 | 1.267 ± 0.212 | 1.267 ± 0.211 | 1.394 ± 0.233 | 0.770 ± 0.028 | 0.770 ± 0.028 | 0.862 ± 0.022 | 200 |
| dropout p=0.3 | 0.0001 ± 0.0001 | 1.025 ± 0.220 | 1.025 ± 0.221 | 1.159 ± 0.256 | 0.792 ± 0.045 | 0.792 ± 0.045 | 0.879 ± 0.020 | 200 |
| dropout p=0.5 | 0.0014 ± 0.0004 | 0.749 ± 0.153 | 0.747 ± 0.154 | 0.869 ± 0.197 | 0.802 ± 0.017 | 0.802 ± 0.017 | 0.882 ± 0.013 | 200 |
| dropout p=0.7 | 0.0826 ± 0.0198 | 0.496 ± 0.082 | 0.414 ± 0.097 | 0.501 ± 0.061 | 0.794 ± 0.033 | 0.793 ± 0.033 | 0.885 ± 0.017 | 200 |
| L2 wd=0.001 | 0.0016 ± 0.0001 | 0.824 ± 0.119 | 0.823 ± 0.119 | 0.864 ± 0.113 | 0.779 ± 0.013 | 0.779 ± 0.013 | 0.867 ± 0.017 | 200 |
| L2 wd=0.01 | 0.0218 ± 0.0005 | 0.545 ± 0.082 | 0.523 ± 0.082 | 0.557 ± 0.055 | 0.769 ± 0.017 | 0.768 ± 0.017 | 0.868 ± 0.021 | 200 |
| L2 wd=0.1 ✅ | 0.3657 ± 0.0189 | 0.475 ± 0.020 | 0.110 ± 0.032 | 0.482 ± 0.007 | 0.785 ± 0.020 | 0.785 ± 0.020 | 0.867 ± 0.010 | 200 |
| L2 wd=0.3 | 0.6931 ± 0.0000 | 0.693 ± 0.000 | -0.000 ± 0.000 | 0.693 ± 0.000 | 0.506 ± 0.000 | 0.336 ± 0.000 | 0.581 ± 0.076 | 200 |
| early stopping | 0.1585 ± 0.0687 | 0.510 ± 0.062 | 0.351 ± 0.063 | 0.532 ± 0.022 | 0.755 ± 0.029 | 0.754 ± 0.029 | 0.830 ± 0.023 | 19 |
| dropout + L2 + early stopping | 0.4959 ± 0.0480 | 0.568 ± 0.028 | 0.072 ± 0.027 | 0.591 ± 0.039 | 0.701 ± 0.037 | 0.698 ± 0.039 | 0.765 ± 0.044 | 44 |

![test summary](noisy_synthetic/test_summary.png)

### 3. Paired comparison against baseline
| Variant | Δ test loss vs baseline (95% CI) | p-value | Δ test accuracy |
|---|---|---|---|
| dropout p=0.1 | +0.181 [+0.012, +0.350] | 0.041 | -0.005 |
| dropout p=0.3 | -0.054 [-0.205, +0.098] | 0.381 | +0.018 |
| dropout p=0.5 | -0.343 [-0.497, -0.189] | 0.004 | +0.027 |
| dropout p=0.7 | -0.711 [-0.881, -0.540] | <0.001 | +0.019 |
| L2 wd=0.001 | -0.348 [-0.488, -0.208] | 0.002 | +0.004 |
| L2 wd=0.01 | -0.655 [-0.834, -0.476] | <0.001 | -0.006 |
| L2 wd=0.1 | -0.730 [-0.952, -0.507] | <0.001 | +0.010 |
| L2 wd=0.3 | -0.519 [-0.736, -0.302] | 0.003 | -0.269 |
| early stopping | -0.680 [-0.875, -0.485] | <0.001 | -0.020 |
| dropout + L2 + early stopping | -0.621 [-0.868, -0.375] | 0.002 | -0.074 |

![sweeps](noisy_synthetic/sweeps.png)

### 4. Findings
- **Chosen on validation loss:** `L2 wd=0.1` — test loss -0.730 vs. baseline (95% CI [-0.952, -0.507], p < 0.001).
- **Significantly lower test loss than baseline (p < 0.05):** `dropout p=0.5`, `dropout p=0.7`, `L2 wd=0.001`, `L2 wd=0.01`, `L2 wd=0.1`, `early stopping`, `dropout + L2 + early stopping`.
- ⚠️ **Over-regularised (underfitting):** training loss is close to chance level (ln 2 = 0.693) for `L2 wd=0.3`.
- **Significantly worse than baseline:** `dropout p=0.1`.
- Lowest mean *test* loss: `L2 wd=0.1`; matches validation-based choice.
- Test accuracy spans 0.701–0.802; average seed-to-seed std is 0.026. Accuracy is meaningfully affected.
- Combining the individually tuned regularisers did **not** beat the best single technique (`L2 wd=0.1`): test loss 0.591 vs. 0.482. Re-tune combinations jointly rather than stacking settings blindly.
- ⚠️ Best dropout rate (0.7) lies at the edge of grid (0.1, 0.3, 0.5, 0.7); wider tuning may improve the result.

Hyperparameters selected on validation loss: dropout p=0.7, L2 wd=0.1.

## Limitations
- Small datasets and 5 seeds yield limited statistical power.
- Early stopping selects an epoch on validation data; test is the unbiased check.
- Small coarse grids may not generalize to other architectures and learning rates.
