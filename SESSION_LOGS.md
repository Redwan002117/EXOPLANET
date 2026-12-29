# Session log

## 2026-12-24: BiLSTM, honest evaluation, new folder layout, thesis rewrite

**Problems found and their causes**
- Notebook from the previous session: strongly unbalanced labels, a TESS query that failed, and "cross-validation F1 ± 0.000" that was not a real cross-validation.
- Thesis claimed 1.000 on every metric. Cause: 10 to 20 stars, trained and tested on the same stars.
- Six of seven reviewed papers were described wrongly and one reference could not be found to exist. Checked against arXiv and Crossref.
- Star data leaked the label: "Solar" placeholder values occurred only for false positives.
- A network failure removed only false positives from an early dataset.
- `server.py` crashed in a plain Windows console because of an emoji in its banner.

**Measures**
- Four-view BiLSTM, 5-fold evaluation with three repeats and paired bootstrap, weekly `auto_train.py`.
- Uniform DR25 star catalogue, placeholder stars removed, build stops if more than 5% of stars fail.
- Files sorted into `src/`, `notebooks/`, `prototype/`, `docs/`, `archive/`; all 830 files verified by checksum, none deleted.
- Thesis rewritten in the supervisor's format; numbers and claims are generated from the result files.

**Verification**
- 16 tests pass after the move; prototype answers with HTTP 200; `Thesis_Report.pdf` rendered and every page inspected.

**Still open**
- Training on all ~4,800 stars, learning curve, first real `auto_train.py` cycle, end-to-end run of the notebook.

## 2026-12-24 (later): false-positive detection added to the thesis
- New section 4.1.2 with three tables and confusion matrices: detection per model, per NASA rejection reason, and per confidence level. Specificity added to Table 3.3; abstract and conclusion updated.
- Finding on 600 stars: 82.9% of false positives caught, 90.7% of planets kept. Eclipsing stars 90.7% caught; signals whose only problem is a neighbouring star 51.7% (40 stars). This is the reason to test the centre-of-light inputs on the full dataset.
- `Thesis_Report.docx` was open in Word, so the build was written to `Thesis_Report_updated.docx/.pdf` (`THESIS_NAME` sets the name).

## 2026-12-24 (release): new guides, server fix, publication
- README, RESULTS, `docs/USER_GUIDE.md` and the technical documentation rewritten; old versions are in `archive/old_documents/`.
- `prototype/server.py` checked the NASA address by substring, so other sites could be requested through it, and it listened on all network interfaces. It now needs the exact https host and listens on this computer only.
- 4,787-star run: XGBoost with all measured values reaches AUC 0.988. Checked for leakage: position data comes from the raw files, and missing values occur in both classes. The other models are still training.
- Development-set tests: adding the four views to XGBoost 0.988 -> 0.992; measured values and views in the Random Forest 0.911 -> 0.989. Not yet part of the published models.

## 2026-12-24 (continuous training)
- `src/keep_training.py` runs the full comparison, report, learning curve and then endless improvement rounds. `run_weekly.cmd` (Sundays 03:00) now starts it, and it ends at once if training is already running. Stop with `auto/STOP`.
- `src/improve.py` tunes XGBoost, Random Forest, BiLSTM and CNN in turn and combines them; `src/fusion_cnn.py` gives the CNN the same inputs as the BiLSTM.
- Verified: 22 tests pass; each sub-model completed a short round on 260 stars; a second start is refused. The endless rounds have not yet run on the full dataset.

## 2026-12-24 (final results on 4,787 stars)
- All models finished. Average of BiLSTM and XGBoost: AUC 0.992, accuracy 96.1%. BiLSTM 0.987; XGBoost with the same measured values 0.988, with the views 0.991; CNN with all inputs 0.985.
- Thesis, README and RESULTS.md rewritten for these results. New section 4.1.2 compares all models with the same information; new section 4.1.5 shows the effect of the number of stars.
- Two ablation runs stopped at a poor solution (AUC 0.70 and 0.79). They are kept and reported.
- Prototype: the NASA lookup failed because NASA appends a log line after the JSON. Fixed in `exoplanet_prototype.html`; one KOI and one TIC lookup checked in the browser. The included star files still hold the old 60-star scores.

## 2026-12-24 (dashboard connected to the final models)
- The web page showed old 60-star files, invented a light curve for searched stars and ran no model for them. Now `src/dashboard.py` and `prototype/server.py` download a KOI, prepare it as in the thesis and score it with the thesis models kept in `saved_models/final/`. All invented data removed. Old star files moved to `archive/first_60_star_run/stars`.
- The networks were trained again to keep their weights: scores of all 4,787 stars are identical to the thesis (difference 0.0).
- `prototype/exoplanet_dashboard_single_file.html` (0.5 MB) holds the page and 50 example stars and needs no server.
- Charts are SVG: dots are the measurements, the line is smoothed for the eye only. Depth of the clear transits kept: median 99.9%, range 93-105%.
- Cause of the stretched chart text: a canvas drawn while hidden by the Docs page got the fallback width of 200 px and was stretched later. SVG with HTML labels does not depend on the drawing width.
- `src/pipeline.py` now writes to `results/pipeline_stars`, so it cannot mix its old format into the example stars.
- Verified: 30 tests pass; browser test of example stars, a new candidate (K00753.01, 92 s including download), a TESS star, an unknown KOI, phone width, and the single file opened without the server.

## 2026-12-24 (double-click starter)
- `start_dashboard.cmd` starts the server and opens the page (`server.py --open`). A second start opens the page of the running server; if another program uses port 8000, it says so.
- Cause of "no answer" from a double-clicked server: a program on this PC force-ends the console process of Windows Terminal after 10-20 s; the next log line then failed and took the reply with it. The server now ignores a lost window (test added), and the starter uses the classic console window, which stays open and stops the server when closed.
- The single file could not analyse new stars but only hinted at it. Its message now says so and names the starter.

## 2026-12-24 (live progress of an analysis)
- The page shows the real step of a running analysis (each downloaded file, folding, each model) with a bar and the elapsed seconds. `dashboard.steps` holds the step, `/progress?koi=` returns it, the page asks twice a second.
- Files: `src/dashboard.py`, `src/build_dataset.py` (optional `progress` callback), `prototype/server.py`, the page, its single-file copy, `tests/test_dashboard.py`, `docs/USER_GUIDE.md`.
- Verified with a real download (K00777.01, 10 files, about 35 s) and a new test.
- The same steps fill the main screen: NASA's values, the curve folded again after each file (a preview; the models get the curve of `prepare()`), then each model's score.
- Stars in the list open with a double-click (a tap or Enter is enough), against missed clicks.
- The smooth line hid a narrow dip of K00820.01, for which NASA lists a 35-hour transit; the width of the smoothing now has an upper limit.

## 2026-12-24 (clearer charts, last signal, starter for a new computer)
- Charts redesigned: axis titles with units, a legend, the transit marked in grey and labelled with depth and duration. Four questions (shape, every second dip, dip half an orbit later, where the CNN looked) each have their own bordered chart with a short answer. Odd and even dips share one chart. A purple strip replaces the colours over the curve.
- New chart "What does each model say?" with the 50% line; the SHAP chart uses plain names and shows the direction.
- Noise made faint planets look like unequal dips (K01196.03: 143% and 87%). The text now gives the noise margin and speaks of a difference only beyond it and above 5%.
- The page always opened K00128.01. It now reopens the signal opened last, also one the user analysed (kept in the browser).
- `start_dashboard.cmd` prepares a new computer: it asks, installs Python 3.13 with winget and the packages of `requirements-dashboard.txt` in `.venv`. Cause of a hidden failure on a new Windows: torch needs `msvcp140.dll` and `vcruntime140_threads.dll`, which only other programs bring. They now come from `msvc-runtime` and are copied into torch's folder.
- Files: the page and its single-file copy, `start_dashboard.cmd`, `requirements-dashboard.txt`, `prototype/server.py`, `tests/test_dashboard.py`, README, `docs/USER_GUIDE.md`.
- Verified: 35 tests; charts of all 50 examples and phone width; rehearsals in a fresh copy with "No", without winget, with a failing winget, from inside a ZIP, with Python but no packages (new star analysed: same score as before) and without any Python. Not verified: the real winget installation of Python and a truly new computer; winget was replaced by a stand-in.

## 2026-12-25 (training stood still: new checks, fixes to the improvement rounds)
- Four rounds after the first brought nothing (96.17% on the 965 test stars). Cause: the models lacked information; settings were not the limit.
- `src/vetting.py` adds 11 checks per signal (9 from the light curve, 2 comparing its times with signals on other stars). All four sub-models read them. The checks alone from the light curve: 96.15% to 96.8% on development stars (XGBoost); with the comparison of times 97.4%.
- Tried and left out: 741 further signals of known stars (no proven gain).
- Fixed in `src/improve.py`: rejected settings were trained again each round until luck could let them in; after a change of the data the combined system shrank to the first retrained model; the BiLSTM got 1 to 3 settings per hour (three programs side by side are twice as fast).
- First results on the 965 test stars, with XGBoost and Random Forest retrained and both networks still old: AUC 0.9892 to 0.9922, accuracy 96.17% to 97.31%, false positives caught 95.57% to 97.21%, planets kept 97.19% to 97.47%.
- Files: `src/vetting.py`, `src/improve.py`, `src/keep_training.py`, `tests/test_improve.py`, both guides. Old models: `auto/improve_before_checks`.
- Verified: 38 tests; the other arrays of `data/kepler_full.npz` are unchanged. Open: BiLSTM and CNN with the checks; the thesis and the dashboard still use the earlier models.

## 2026-12-25 (dashboard with the new four-model system)
- BiLSTM (14:18) and CNN (15:39) were accepted with the checks. All four retrained: AUC 0.9921, accuracy 97.10% on the 965 test stars. The best system of the thesis reaches 96.37% on the same stars. Later turns of XGBoost, Random Forest and BiLSTM brought nothing.
- Correction: earlier notes said 958 test stars; there are 965. The percentages were right.
- The verdict on the page now comes from the combined system. `python src/dashboard.py --models` copies the models in use to `saved_models/improved` (9.6 MB, in Git). The best system of the thesis stays on the page for comparison.
- A training star is scored by the version that never saw it, now also when only another signal of that star was used.
- The same 50 example stars: 3 wrong instead of 11 (ten of them were chosen because the thesis system was wrong).
- Files: `src/dashboard.py`, the page and its single-file copy, `results/stars`, `tests/test_dashboard.py`, README and both guides.
- Thesis: section 3.7 now describes this page, its models and their test; 3.8.1 says that only the prototype uses them. Chapter 4 is unchanged. Word and PDF rebuilt (62 pages), text compared with the version before.

## 2026-12-25, 21:00 (training starts at sign-in)
- Problem: the training stopped at 20:38 and did not come back. Cause: the computer was restarted, and the Windows task "Exoplanet auto-train" started only on Sundays at 03:00. That task also ended training after 8 hours and needed a network connection.
- Measures: the task now also starts 2 minutes after sign-in, without time limit and without waiting for the network. `run_weekly.cmd` says in its window what it does.
- Files: `run_weekly.cmd`, `docs/USER_GUIDE.md`.
- Verified: started through the task, it continued the saved search. Not verified: a real sign-in after a restart.

## 2026-12-26 (training stopped after one failed search)
- Problem: training ended on December 25 at 21:10. The three BiLSTM searches failed at once without a message, and one failed search ended the whole program.
- Cause of the failed searches: exit code `0xc0000142`. A script of the owner closes console windows without a title, and it closed the window of the training a few seconds after the Windows task had opened it. XGBoost and Random Forest go on without a window, but BiLSTM and CNN start further programs, which need it. Shown by a side-by-side test of the task with and without a window.
- Measures: a run without end now writes the exit codes and goes on with the next model; it gives up only after three whole rounds in which every model failed. Single rounds still end with the error.
- The Windows task now starts the training without a window (`conhost.exe --headless`). The script of the owner is unchanged.
- Files: `src/improve.py`, `tests/test_improve.py`, `run_weekly.cmd`, `docs/USER_GUIDE.md`.
- Noticed: Windows reports bad blocks on both hard disks of the training computer (not on the SSD that holds this project).

## 2026-12-29 (end of the session)
- From December 26, 12:00 to December 29, 20:13, training finished 116 turns of the four models without a failure. None was accepted. The system stays at AUC 0.9921 and 97.10% accuracy on the 965 test stars.
- Meaning: the search for better settings has reached its limit with these stars and inputs. More accuracy would need new information, as with the 11 checks of December 25.
- State: training goes on through the Windows task "Exoplanet auto-train". Not verified: its start after a real restart of the computer, the dashboard starter on a new computer, and the Colab notebook from start to end.
