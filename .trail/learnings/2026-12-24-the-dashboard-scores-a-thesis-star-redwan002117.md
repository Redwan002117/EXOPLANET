---
title: The dashboard scores a thesis star only with the model that never saw it
author: Redwan002117
date: 2026-12-24
branch: feat/connect-dashboard
cost: { minutes: 1, tokens: 5572 }
id: l-4cec9533
scope: repo
status: active
src: agent
touches:
  - prototype/server.py
  - prototype/exoplanet_prototype.html
---

## Decided
- The web page uses the models of the thesis itself, not the models of the endless improvement rounds, because the page must show the numbers that are printed in the thesis. The improved models change over time and are not in git.
- A star of the thesis is scored by the one cross-validation model that did not train on it; any other star gets the average of all five. Averaging all five for a thesis star would show scores that are too good, since four of them trained on it.
- TESS stars get NASA's values only, because no model was tested on them.
- Charts show the measurements as dots and a smoothed line on top, so smoothing never hides data. The window stays narrower than half a transit, so that a second dip remains visible.

## Tried and ruled out
- Drawing on a canvas: a chart drawn while its page is hidden gets a wrong width and is stretched later. SVG lines with labels as page text do not depend on the width.
- Keeping the Random Forest: its files are too large, so only its saved test scores are shown.

## Watch out
- The single-file page is a copy. Build it again after every change to the page or the example stars; a test fails otherwise.
- Training the networks again gave exactly the same scores, but only with the same thread count and library versions.

In the code: `python src/dashboard.py --export --single-file`, `saved_models/final/stars.csv` (column fold), `smoothLine` in the page.
