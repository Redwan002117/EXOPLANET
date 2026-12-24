# Results

## 600 stars (complete)

300 confirmed planets and 300 false positives, one signal per star. Mean ± standard deviation over three
repeats of five-fold cross-validation, with a fixed threshold of 0.5.

| Model | AUC | Accuracy | F1 | MCC |
| --- | --- | --- | --- | --- |
| Average of BiLSTM and XGBoost | 0.956 ± 0.003 | 0.868 ± 0.007 | 0.873 ± 0.006 | 0.738 ± 0.014 |
| Four-view BiLSTM + depth, period, duration | 0.938 ± 0.004 | 0.862 ± 0.010 | 0.866 ± 0.010 | 0.726 ± 0.019 |
| Dual-view 1D CNN | 0.933 ± 0.005 | 0.866 ± 0.010 | 0.870 ± 0.009 | 0.734 ± 0.020 |
| XGBoost, 30 features | 0.911 ± 0.006 | 0.846 ± 0.005 | 0.851 ± 0.005 | 0.693 ± 0.010 |
| Random Forest, 30 features | 0.899 ± 0.006 | 0.828 ± 0.004 | 0.835 ± 0.005 | 0.659 ± 0.009 |

**What is proven** (paired bootstrap, 95% interval of the AUC difference)

- The BiLSTM is better than XGBoost with 30 features: +0.032 (+0.010 to +0.057).
- The BiLSTM and the CNN cannot be separated: +0.002 (−0.014 to +0.020).
- The average is better than the BiLSTM alone: +0.013 (+0.002 to +0.024).
- The secondary view helps: +0.052 (+0.030 to +0.075). The odd and even views do not show a gain.

### False positives

The average catches 82.9% of the false positives and keeps 90.7% of the planets.

| Reason NASA gave for the rejection | Stars | Caught |
| --- | --- | --- |
| Shape is not like a transit | 31 | 92.5% |
| Eclipse by another star | 190 | 90.7% |
| Same period as another object | 78 | 76.5% |
| Light comes from a neighbouring star | 137 | 69.6% |

When a neighbouring star is the only reason, 51.7% are caught (40 stars).

## 4,787 stars (still running)

1,854 planets and 2,933 false positives. Only these models are complete:

| Model | AUC | Accuracy | False positives caught | Planets kept |
| --- | --- | --- | --- | --- |
| XGBoost, 30 features + all measured values | 0.988 | 95.1% | 94.7% | 95.6% |
| XGBoost, 30 features | 0.920 | 84.1% | 85.6% | 81.7% |
| Random Forest, 30 features | 0.916 | 83.3% | 83.1% | 83.6% |

Most of the gain comes from the measured values, not from the extra stars. With them, 93.4% of the signals whose
only problem is a neighbouring star are caught, compared with 61.9% without them.

## Limits

- The two datasets have a different share of planets, so compare them by AUC and not by accuracy.
- NASA used similar tests, including the movement of the light, to decide some labels. The scores partly measure
  agreement with NASA's method.
- Tested only on Kepler signals with a period of 0.5 to 100 days and a signal-to-noise ratio of at least 10.
  Nothing is claimed for TESS or for weaker signals.
- A "planet" verdict does not confirm a planet. That needs follow-up observations.

## Earlier results

The first thesis version reported 1.000 for every metric, because models were tested on their own training stars.
A later [60-star run](archive/old_documents/RESULTS_first_60_stars.md) had too few stars and counted candidates as
planets. Neither should be cited.
