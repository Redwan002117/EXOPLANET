Out-of-fold results on 600 real Kepler stars (300 planets, 300 false positives).
Mean +/- standard deviation over repeats; threshold fixed at 0.5.

| Model | AUC | Accuracy | Bal. acc. | F1 | MCC |
|---|---|---|---|---|---|
| Odd-Even BiLSTM + depth, period, duration | 0.938 ± 0.004 | 0.862 ± 0.010 | 0.862 ± 0.010 | 0.866 ± 0.010 | 0.726 ± 0.019 |
| Odd-Even BiLSTM, views only | 0.886 ± 0.006 | 0.820 ± 0.006 | 0.820 ± 0.006 | 0.831 ± 0.005 | 0.646 ± 0.012 |
| without secondary view | 0.824 ± 0.009 | 0.761 ± 0.002 | 0.761 ± 0.002 | 0.786 ± 0.004 | 0.537 ± 0.008 |
| without odd/even comparison | 0.897 ± 0.009 | 0.827 ± 0.005 | 0.827 ± 0.005 | 0.836 ± 0.005 | 0.658 ± 0.011 |
| primary view only (plain BiLSTM) | 0.820 ± 0.010 | 0.779 ± 0.006 | 0.779 ± 0.006 | 0.804 ± 0.003 | 0.577 ± 0.008 |
| Control: CNN encoder, same 4 views | 0.890 ± 0.004 | 0.826 ± 0.005 | 0.826 ± 0.005 | 0.833 ± 0.004 | 0.655 ± 0.009 |
| Control: XGBoost on the 4 views | 0.938 ± 0.005 | 0.849 ± 0.005 | 0.849 ± 0.005 | 0.857 ± 0.005 | 0.703 ± 0.011 |
| Notebook DualViewCNN | 0.933 ± 0.005 | 0.866 ± 0.010 | 0.866 ± 0.010 | 0.870 ± 0.009 | 0.734 ± 0.020 |
| XGBoost, 30 features with repaired odd/even + secondary | 0.911 ± 0.006 | 0.846 ± 0.005 | 0.846 ± 0.005 | 0.851 ± 0.005 | 0.693 ± 0.010 |
| Notebook XGBoost, 30 features | 0.909 ± 0.002 | 0.845 ± 0.006 | 0.845 ± 0.006 | 0.850 ± 0.006 | 0.691 ± 0.012 |
| Random Forest, 30 features with repaired odd/even + secondary | 0.899 ± 0.006 | 0.828 ± 0.004 | 0.828 ± 0.004 | 0.835 ± 0.005 | 0.659 ± 0.009 |
| Notebook Random Forest, 30 features | 0.895 ± 0.004 | 0.828 ± 0.010 | 0.828 ± 0.010 | 0.833 ± 0.011 | 0.657 ± 0.021 |
| Average of proposed BiLSTM and repaired XGBoost | 0.956 ± 0.003 | 0.868 ± 0.007 | 0.868 ± 0.007 | 0.873 ± 0.006 | 0.738 ± 0.014 |

AUC advantage of "Odd-Even BiLSTM + depth, period, duration" (repeats averaged per star, 2000 paired bootstraps over stars):

| Compared with | Difference | 95% interval |
|---|---|---|
| Odd-Even BiLSTM, views only | +0.046 | +0.031 to +0.063 |
| without secondary view | +0.099 | +0.074 to +0.123 |
| without odd/even comparison | +0.031 | +0.019 to +0.043 |
| primary view only (plain BiLSTM) | +0.095 | +0.069 to +0.120 |
| Control: CNN encoder, same 4 views | +0.040 | +0.021 to +0.061 |
| Control: XGBoost on the 4 views | +0.005 | -0.008 to +0.018 |
| Notebook DualViewCNN | +0.002 | -0.014 to +0.020 |
| XGBoost, 30 features with repaired odd/even + secondary | +0.032 | +0.010 to +0.057 |
| Notebook XGBoost, 30 features | +0.034 | +0.011 to +0.060 |
| Random Forest, 30 features with repaired odd/even + secondary | +0.044 | +0.021 to +0.070 |
| Notebook Random Forest, 30 features | +0.048 | +0.023 to +0.075 |
| Average of proposed BiLSTM and repaired XGBoost | -0.013 | -0.024 to -0.002 |
