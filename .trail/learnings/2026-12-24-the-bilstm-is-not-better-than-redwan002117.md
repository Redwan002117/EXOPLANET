---
title: The BiLSTM is not better than XGBoost once both get the same information
author: Redwan002117
date: 2026-12-24
branch: preview
cost: { minutes: 19, tokens: 384772 }
id: l-044e0943
scope: repo
status: active
src: agent
touches:
  - docs/thesis/results_text.py
  - prototype/exoplanet_prototype.html
---

## Decided
Say this openly in the thesis. With the light curve alone the networks win clearly (0.954 against 0.920). With the measured values the BiLSTM and XGBoost tie (0.987 and 0.988), and XGBoost with the views is slightly ahead (0.991). The odd and even views add nothing proven once the measured values are present.
## Watch out
A single training run can stop at a poor solution (AUC 0.70 instead of 0.93) and inflate an ablation gain. Check the score of every run before quoting a gain.
NASA appends a log line after its JSON reply, so cut the text at the last bracket before parsing.
In the code: docs/thesis/results_text.py, results/cv_full, prototype/exoplanet_prototype.html.
