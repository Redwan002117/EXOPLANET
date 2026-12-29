---
title: Training that Windows starts by itself must run without a window
author: Redwan002117
date: 2026-12-26
branch: docs/training-without-window
cost: { minutes: 43, tokens: 538236 }
id: l-05bc020a
scope: repo
status: active
src: agent
touches:
  - SESSION_LOGS.md
  - docs/USER_GUIDE.md
  - src/improve.py
  - tests/test_improve.py
  - run_weekly.cmd
  - docs/thesis/Thesis_Report.docx
  - docs/thesis/Thesis_Report.pdf
  - docs/thesis/thesis.md
  - README.md
  - docs/technical/Technical_Documentation.md
---

## Decided
The scheduled training starts without a window. The BiLSTM and the CNN start further programs, and those need a working console. On the training computer a clean-up script closes windows without a title within seconds, so a visible window does not last.
In the code: the task runs `conhost.exe --headless cmd.exe /c ...\run_weekly.cmd`; `src/improve.py` writes the exit codes of failed search programs.
## Tried and ruled out
Letting the task open a normal window: it was closed after about 15 seconds. XGBoost and Random Forest went on, so training looked healthy, and the networks failed 12 minutes later with exit code 0xc0000142 and no message.
Suspecting memory, the drive or PyTorch: the same search ran normally when started by hand.
Hiding only the search programs: their output would be lost, and Ctrl+C would no longer reach them.
## Watch out
After a change of the automatic start, wait for the first result of the BiLSTM. A running XGBoost proves nothing.
