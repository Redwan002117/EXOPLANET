---
title: "The dashboard's verdict now comes from a fixed copy of the improved four-model system"
author: Redwan002117
date: 2026-12-25
branch: feat/dashboard-four-model-system
cost: { minutes: 13, tokens: 68311 }
id: l-632099e4
scope: repo
status: active
replaces: l-4cec9533
src: agent
touches:
  - src/dashboard.py
  - prototype/exoplanet_prototype.html
  - prototype/server.py
  - tests/test_dashboard.py
---

## Decided
- The user chose to put the improved system on the page, so the verdict no longer is the average printed in the thesis. The best system of the thesis stays on the page as a comparison, measured on the same 965 test stars, because cross-validation numbers over all stars cannot be compared with them.
- The page reads a fixed copy that is in git, not the models of the running training. Otherwise its numbers would change by themselves, and a new computer would have no models.
- A training star is scored only by the one of three versions that never saw it. This is decided by the star, not by the signal, because a second signal of a known star shares its star with the training data.
- Random Forest trees are kept as plain numbers (2 MB), so they do not break when scikit-learn changes.
- TESS stars get NASA's values only, because no model was tested on them.

## Tried and ruled out
- Drawing on a canvas: a chart drawn while its page is hidden gets a wrong width and is stretched later.
- Showing the light-curve-only models of the thesis too: six more rows that do not take part in the verdict.

## Watch out
- The last retraining of BiLSTM and CNN made the combined accuracy 0.2 points lower (2 of 965 stars), which is noise. Going back to the higher number would mean choosing by the test stars.
- A dashboard that was running before the update keeps the old models in memory: start it again.
- The number of wrong example stars is written in the guide, the help page, a test and section 3.7 of the thesis. That section also names the accuracies on the 965 test stars.

In the code: `python src/dashboard.py --models --export --single-file`, `saved_models/improved`, `versions()`, `Forest`.
