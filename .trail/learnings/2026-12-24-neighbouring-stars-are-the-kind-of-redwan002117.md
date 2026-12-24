---
title: Neighbouring stars are the kind of false positive the models miss most
author: Redwan002117
date: 2026-12-24
branch: feat/odd-even-bilstm
cost: { minutes: 3, tokens: 188020 }
id: l-073cf3c7
scope: repo
status: active
src: agent
touches:
  - docs/thesis/results_text.py
---

## Decided
Report false positives by NASA's rejection reason, not only as one total. The reasons are used for analysis only and never as model input, because they contain the answer.
## Watch out
On 600 stars the average of BiLSTM and XGBoost catches about 91% of eclipsing stars but only about half of the signals whose sole problem is a neighbouring star (40 stars, wide interval). The shape of the dip cannot show this; the movement of the centre of light might.
In the code: false_positives() in docs/thesis/results_text.py, flags in results/koi_false_positive_flags.csv, star order in ids.txt beside the predictions.
