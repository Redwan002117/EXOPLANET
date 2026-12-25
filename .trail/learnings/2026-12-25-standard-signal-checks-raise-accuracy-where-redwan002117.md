---
title: Standard signal checks raise accuracy where more tuning no longer does
author: Redwan002117
date: 2026-12-25
branch: feat/training-more-signals-and-checks
cost: { minutes: 43, tokens: 504182 }
id: l-93e5669c
scope: repo
status: active
src: agent
touches:
  - ".gitattributes"
  - README.md
  - SESSION_LOGS.md
  - docs/USER_GUIDE.md
  - prototype/exoplanet_dashboard_single_file.html
  - prototype/exoplanet_prototype.html
  - prototype/server.py
  - requirements-dashboard.txt
  - run_weekly.cmd
  - start_dashboard.cmd
---

## Decided
After about 300 settings the scores stood still, because information was missing and not tuning. All four sub-models now read 11 extra checks: nine from the light curve and two that ask whether a signal on another star repeats at the same times. On development stars XGBoost rose from 96.2% to 97.4% accuracy and the Random Forest from 95.6% to 97.2%.
Settings that the gate rejected are not trained again. Each repeat with a new random start was another chance to pass by luck.
## Tried and ruled out
Adding the 741 further signals of stars that are already in the data: no proven gain (89.8% sure for XGBoost, 54% for the forest).
## Watch out
Say where the gain comes from. The light-curve checks alone give 96.8%. The comparison of times resembles a test NASA itself uses to reject signals, and works only for signals in NASA's list. It reads times and depths, never a label.
The number of signals on a star would also help, but NASA confirmed many planets because of it, so it is left out.
A sub-model must stay in the combined system after a change of data until it is retrained; before, the system shrank to one model.
In the code: src/vetting.py, src/improve.py, src/keep_training.py; old models are in auto/improve_before_checks.
