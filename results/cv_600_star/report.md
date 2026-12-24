Out-of-fold results on 591 real Kepler stars (300 planets, 291 false positives).
Mean +/- standard deviation over repeats; threshold fixed at 0.5.

| Model | AUC | Accuracy | Bal. acc. | F1 | MCC |
|---|---|---|---|---|---|
| Odd-Even BiLSTM + signal and star properties | 0.945 ± 0.008 | 0.874 ± 0.003 | 0.873 ± 0.003 | 0.882 ± 0.004 | 0.752 ± 0.008 |
| XGBoost, repaired features + signal and star properties | 0.940 ± 0.001 | 0.874 ± 0.004 | 0.873 ± 0.004 | 0.880 ± 0.004 | 0.749 ± 0.008 |
| XGBoost, repaired features + depth, period, duration | 0.927 ± 0.001 | 0.858 ± 0.001 | 0.858 ± 0.001 | 0.865 ± 0.001 | 0.718 ± 0.002 |
| Odd-Even BiLSTM + depth, period, duration | 0.940 ± 0.010 | 0.870 ± 0.007 | 0.869 ± 0.007 | 0.878 ± 0.008 | 0.744 ± 0.016 |

AUC advantage of "Odd-Even BiLSTM + signal and star properties" (repeats averaged per star, 2000 paired bootstraps over stars):

| Compared with | Difference | 95% interval |
|---|---|---|
| XGBoost, repaired features + signal and star properties | +0.010 | -0.010 to +0.030 |
| XGBoost, repaired features + depth, period, duration | +0.022 | -0.002 to +0.045 |
| Odd-Even BiLSTM + depth, period, duration | +0.004 | -0.004 to +0.011 |
