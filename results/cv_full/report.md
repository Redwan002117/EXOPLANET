Out-of-fold results on 4787 real Kepler stars (1854 planets, 2933 false positives).
Mean +/- standard deviation over repeats; threshold fixed at 0.5.

| Model | AUC | Accuracy | Bal. acc. | F1 | MCC |
|---|---|---|---|---|---|
| Odd-Even BiLSTM + signal, centroid and star properties | 0.987 ± 0.000 | 0.949 ± 0.001 | 0.951 ± 0.002 | 0.936 ± 0.002 | 0.895 ± 0.003 |
| XGBoost, repaired features + signal, centroid and star properties | 0.988 ± 0.000 | 0.951 ± 0.001 | 0.952 ± 0.001 | 0.938 ± 0.001 | 0.897 ± 0.001 |
| BiLSTM with everything except the odd/even comparison | 0.987 ± 0.000 | 0.952 ± 0.000 | 0.953 ± 0.001 | 0.939 ± 0.001 | 0.899 ± 0.001 |
| Random Forest, repaired features + signal, centroid and star properties | 0.986 ± 0.000 | 0.947 ± 0.000 | 0.949 ± 0.000 | 0.933 ± 0.000 | 0.889 ± 0.001 |
| XGBoost, features, all measured values and the 4 views | 0.991 ± 0.000 | 0.961 ± 0.001 | 0.961 ± 0.001 | 0.950 ± 0.001 | 0.918 ± 0.002 |
| Extra Trees, features, all measured values and the 4 views | 0.991 ± 0.000 | 0.958 ± 0.001 | 0.958 ± 0.001 | 0.947 ± 0.001 | 0.913 ± 0.002 |
| Dual-view CNN + the 4 views and all measured values | 0.985 ± 0.001 | 0.948 ± 0.002 | 0.948 ± 0.003 | 0.934 ± 0.003 | 0.892 ± 0.005 |
| Odd-Even BiLSTM + signal and star properties | 0.968 ± 0.000 | 0.910 ± 0.002 | 0.911 ± 0.001 | 0.887 ± 0.002 | 0.814 ± 0.003 |
| XGBoost, repaired features + signal and star properties | 0.958 ± 0.000 | 0.887 ± 0.001 | 0.887 ± 0.001 | 0.859 ± 0.001 | 0.766 ± 0.002 |
| XGBoost, repaired features + depth, period, duration | 0.942 ± 0.000 | 0.869 ± 0.002 | 0.870 ± 0.002 | 0.838 ± 0.003 | 0.730 ± 0.004 |
| Odd-Even BiLSTM + depth, period, duration + centroid shift | 0.986 ± 0.000 | 0.947 ± 0.003 | 0.948 ± 0.003 | 0.933 ± 0.003 | 0.890 ± 0.005 |
| XGBoost, repaired features + period, duration + centroid shift | 0.985 ± 0.000 | 0.947 ± 0.001 | 0.948 ± 0.001 | 0.933 ± 0.001 | 0.890 ± 0.002 |
| Odd-Even BiLSTM + depth, period, duration | 0.963 ± 0.001 | 0.900 ± 0.004 | 0.900 ± 0.002 | 0.874 ± 0.004 | 0.792 ± 0.006 |
| Odd-Even BiLSTM, views only | 0.954 ± 0.001 | 0.886 ± 0.002 | 0.886 ± 0.001 | 0.857 ± 0.001 | 0.764 ± 0.003 |
| without secondary view | 0.927 ± 0.011 | 0.848 ± 0.019 | 0.846 ± 0.016 | 0.811 ± 0.020 | 0.685 ± 0.036 |
| without odd/even comparison | 0.951 ± 0.002 | 0.882 ± 0.003 | 0.881 ± 0.002 | 0.852 ± 0.003 | 0.755 ± 0.005 |
| primary view only (plain BiLSTM) | 0.929 ± 0.011 | 0.853 ± 0.016 | 0.850 ± 0.012 | 0.815 ± 0.015 | 0.694 ± 0.028 |
| Control: CNN encoder, same 4 views | 0.946 ± 0.001 | 0.873 ± 0.004 | 0.874 ± 0.003 | 0.843 ± 0.004 | 0.738 ± 0.007 |
| Notebook DualViewCNN | 0.955 ± 0.001 | 0.890 ± 0.002 | 0.890 ± 0.001 | 0.863 ± 0.001 | 0.772 ± 0.003 |
| XGBoost, 30 features with repaired odd/even + secondary | 0.920 ± 0.000 | 0.841 ± 0.002 | 0.837 ± 0.002 | 0.799 ± 0.002 | 0.668 ± 0.004 |
| Random Forest, 30 features with repaired odd/even + secondary | 0.915 ± 0.001 | 0.833 ± 0.002 | 0.833 ± 0.002 | 0.795 ± 0.002 | 0.656 ± 0.004 |
| Average of proposed BiLSTM and repaired XGBoost | 0.964 ± 0.001 | 0.901 ± 0.001 | 0.901 ± 0.001 | 0.876 ± 0.002 | 0.795 ± 0.003 |
| Average of BiLSTM and XGBoost, both with centroid shift | 0.991 ± 0.000 | 0.959 ± 0.001 | 0.961 ± 0.001 | 0.948 ± 0.002 | 0.914 ± 0.003 |
| Average of BiLSTM and XGBoost, both with everything | 0.992 ± 0.000 | 0.961 ± 0.001 | 0.963 ± 0.001 | 0.951 ± 0.001 | 0.920 ± 0.002 |

AUC advantage of "Odd-Even BiLSTM + signal, centroid and star properties" (repeats averaged per star, 2000 paired bootstraps over stars):

| Compared with | Difference | 95% interval |
|---|---|---|
| XGBoost, repaired features + signal, centroid and star properties | -0.000 | -0.003 to +0.002 |
| BiLSTM with everything except the odd/even comparison | -0.001 | -0.002 to +0.000 |
| Random Forest, repaired features + signal, centroid and star properties | +0.002 | -0.001 to +0.004 |
| XGBoost, features, all measured values and the 4 views | -0.004 | -0.005 to -0.002 |
| Extra Trees, features, all measured values and the 4 views | -0.003 | -0.004 to -0.001 |
| Dual-view CNN + the 4 views and all measured values | -0.001 | -0.002 to +0.001 |
| Odd-Even BiLSTM + signal and star properties | +0.017 | +0.014 to +0.020 |
| XGBoost, repaired features + signal and star properties | +0.030 | +0.025 to +0.035 |
| XGBoost, repaired features + depth, period, duration | +0.045 | +0.040 to +0.051 |
| Odd-Even BiLSTM + depth, period, duration + centroid shift | +0.000 | -0.001 to +0.001 |
| XGBoost, repaired features + period, duration + centroid shift | +0.003 | -0.000 to +0.005 |
| Odd-Even BiLSTM + depth, period, duration | +0.021 | +0.017 to +0.024 |
| Odd-Even BiLSTM, views only | +0.029 | +0.025 to +0.034 |
| without secondary view | +0.048 | +0.043 to +0.054 |
| without odd/even comparison | +0.032 | +0.028 to +0.037 |
| primary view only (plain BiLSTM) | +0.050 | +0.044 to +0.056 |
| Control: CNN encoder, same 4 views | +0.036 | +0.032 to +0.041 |
| Notebook DualViewCNN | +0.028 | +0.024 to +0.033 |
| XGBoost, 30 features with repaired odd/even + secondary | +0.067 | +0.060 to +0.074 |
| Random Forest, 30 features with repaired odd/even + secondary | +0.071 | +0.064 to +0.079 |
| Average of proposed BiLSTM and repaired XGBoost | +0.022 | +0.018 to +0.026 |
| Average of BiLSTM and XGBoost, both with centroid shift | -0.003 | -0.004 to -0.001 |
| Average of BiLSTM and XGBoost, both with everything | -0.004 | -0.005 to -0.002 |
