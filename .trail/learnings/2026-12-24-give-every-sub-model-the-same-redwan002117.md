---
title: Give every sub-model the same information before comparing or tuning them
author: Redwan002117
date: 2026-12-24
branch: feat/continuous-training
cost: { minutes: 25, tokens: 139310 }
id: l-f20a05c1
scope: repo
status: active
src: agent
touches:
  - README.md
  - RESULTS.md
  - SESSION_LOGS.md
  - archive/notebooks/exoplanet_colab_december.ipynb
  - archive/notebooks/exoplanet_colab_fixed.ipynb
  - archive/notebooks/exoplanet_colab_original.ipynb
  - archive/old_documents/RESULTS_first_60_stars.md
  - archive/old_documents/Technical_Documentation_June2026.docx
  - archive/old_documents/Technical_Documentation_June2026.pdf
  - archive/old_documents/Thesis_Report.docx
---

## Decided
The CNN and Random Forest were judged without the measured values and views that the BiLSTM had. They now have variants with the same inputs. On development stars this lifted the tree models from about 0.91 to 0.99, much more than any tuning.
A tuned sub-model replaces the current one only when a bootstrap is at least 95% sure, because endless rounds would otherwise collect lucky results.
## Watch out
The gate stars are used in every round, so quote the test score, never the gate score.
On Windows os.kill(pid, 0) ends the program instead of testing it; the lock is a file lock held by the operating system.
In the code: src/keep_training.py, src/improve.py, src/fusion_cnn.py.
