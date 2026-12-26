# User guide

Run every command from the project folder, with the virtual environment active.

1. [Install](#1-install)
2. [Build a dataset](#2-build-a-dataset)
3. [Train and compare models](#3-train-and-compare-models)
4. [Automatic retraining](#4-automatic-retraining)
5. [Test one star](#5-test-one-star)
6. [Use the prototype](#6-use-the-prototype)
7. [Use Google Colab](#7-use-google-colab)
8. [Rebuild the thesis](#8-rebuild-the-thesis)
9. [Solve problems](#9-solve-problems)

## 1. Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest tests
```

All tests should pass. They need no downloaded data.

## 2. Build a dataset

```powershell
python src/build_dataset.py --per-class 300 --out data/kepler_600.npz
```

| Option | Meaning |
| --- | --- |
| `--per-class` | Stars per class. `4000` takes every usable star |
| `--quarters` | Kepler observing quarters per star; default 10, about two and a half years |
| `--threads` | Simultaneous downloads |
| `--out` | File to write |

The full set of about 4,800 stars took a little over two hours to download on our connection.
Finished stars are kept, so an interrupted download continues when you run the same command again. Nothing is
written if more than 5% of the stars fail.

## 3. Train and compare models

```powershell
python src/evaluate_models.py --model oe_plus --data data/kepler_600.npz --out results/my_run
python src/evaluate_models.py --model xgb_fixed --data data/kepler_600.npz --out results/my_run
python src/evaluate_models.py --report --out results/my_run
```

The report is also saved as `results/my_run/report.md`. Always give a new `--out` folder: files of the same name
are replaced.

| Model name | What it is |
| --- | --- |
| `oe_full` | BiLSTM, four views and all measured values |
| `oe_plus` | BiLSTM, four views with depth, period and duration |
| `xgb_full`, `xgb_fixed` | XGBoost with and without the measured values |
| `rf_full`, `rf_fixed` | Random Forest with and without the measured values |
| `xgb_all`, `rf_all` | Tree models with features, measured values and the four views |
| `nb_cnn`, `cnn_full` | Dual-view 1D CNN; `_full` also reads the four views and measured values |
| `primary_only`, `no_secondary`, `no_odd_even`, `full_no_oe` | BiLSTM with one part removed |

Run `python src/evaluate_models.py --help` for all names. To use several processor cores, run different folds in
separate terminals, for example `--folds 0 1`, `--folds 2 3` and `--folds 4`.

`bash src/run_full.sh 4` repeats the whole experiment with four processes. It takes hours and skips finished
parts when restarted.

## 4. Automatic retraining

```powershell
python src/keep_training.py
```

This runs one stage after another without further input:

1. It compares every model on all stars and skips finished parts.
2. It writes the report and the learning curve.
3. It improves XGBoost, the Random Forest, the BiLSTM and the CNN in turn, round after round.

A new version of a sub-model is used only if a test on separate stars is at least 95% sure that it is better.
The first start adds 11 standard checks of every signal to the dataset, which takes a few minutes.
Once a week NASA's current labels are read again. The program needs `data/kepler_full.npz` from step 2, runs at low
priority, and continues where it stopped.

| To do this | Use |
| --- | --- |
| See what was tried | `python src/improve.py --status` |
| Stop at the next safe point | `New-Item auto/STOP` |
| Allow it to start again | `Remove-Item auto/STOP` |
| See why a model failed | the end of `auto/weekly.log`; training goes on with the next model |
| Run a single round | `python src/improve.py --rounds 1` |

`run_weekly.cmd` starts the same program and writes to `auto/weekly.log`. To continue after a restart
of the computer, add it to Windows Task Scheduler with the trigger "At log on" and, under Settings, switch off the
time limit for the task. As its program use `conhost.exe` with the arguments
`--headless cmd.exe /c C:\Dev\exoplanet\run_weekly.cmd` (your own path), so that no window opens. The BiLSTM and the CNN
cannot start (exit code `0xc0000142`) when something closes the window of the training. The file does nothing if
training is already running. If Python is not in `C:\Python314`, change the path in that file first.

`src/auto_train.py` is the earlier version, which retrains only the BiLSTM.

## 5. Test one star

This needs one finished improvement round.

```powershell
python src/improve.py --predict K00069.01
```

The answer gives the verdict of the combined system, the score of each sub-model and NASA's own verdict. Use the KOI
format: `K`, five digits, a dot and two digits. A score near 0.5 means the system is unsure.

## 6. Use the prototype

On Windows, double-click `start_dashboard.cmd` in the project folder. It starts the server and opens the page; close its
window to stop it.

**On a new computer** the same double-click is enough; nothing has to be installed before. It needs Windows 10 or 11
(64 bit), internet and about 1.5 GB of disk space. If you got the project as a ZIP file, choose **Extract All** first.
The starter lists what is missing and asks before it installs anything: Python 3.13 for your user account, if no suitable
Python is found, and the packages of `requirements-dashboard.txt` in the folder `.venv`. This takes a few minutes and
happens only once. Windows may warn about a file from the internet; then choose **More info > Run anyway**.
To undo it, delete the folder `.venv` and uninstall Python in the Windows settings.

On other systems, install the packages with `pip install -r requirements-dashboard.txt` and run:

```powershell
python prototype/server.py
```

1. Open <http://localhost:8000/exoplanet_prototype.html>. Fifty example stars load by themselves. The system judged
   three of them wrongly. That is more than its usual 3 in 100, because ten stars were chosen on which the best system
   of the thesis was wrong.
2. Double-click a star to see its light curve, the score of each model and the charts that explain them. The page
   opens again with the signal you opened last.
   - Grey marks the transit. Dots are the measured values; the line is smoothed for the eye only.
   - The purple strip under a chart is dark where a network looked most (Grad-CAM for the CNN, attention for the BiLSTM).
   - Blue bars speak for a planet, red bars against one. The longer the bar, the stronger.
   - "±" is the margin due to noise. Compare two dips only if they differ by more than that.
3. To analyse another Kepler star, type its KOI number, for example `K00755.01`. The server downloads the light curve
   from NASA and runs the models. The first time can take a minute or two.
   The main screen fills in as results arrive: NASA's values, the light curve after every downloaded file, then the
   score of each model. You can open another star meanwhile; **Show live view** brings you back.

The verdict comes from the combined system of step 4: XGBoost, Random Forest, BiLSTM and CNN. The page uses a fixed copy
in `saved_models/improved/`, so it stays the same while the training goes on. It also shows the best system of the
thesis for comparison. A star that helped to train the models is scored by a version that never saw it. For a TESS number (TIC) the page shows NASA's values only, because the models were tested on Kepler stars.

**Without Python or a server:** double-click `prototype/exoplanet_dashboard_single_file.html`. It is one file with the
example stars packed inside, so you can also send it by email. Analysing new stars still needs the server.

The same analysis without the page:

```powershell
python src/dashboard.py --star K00755.01
```

To give the page the models that the training uses now, run this at the end of a round, then the tests:

```powershell
python src/dashboard.py --models --export --single-file
```

If the number of wrong example stars changes, correct it here, in the help of the page, in
`tests/test_dashboard.py` and in section 3.7 of `docs/thesis/thesis.md`.

Press `Ctrl+C` to stop the server. It accepts connections from your own computer only.

## 7. Use Google Colab

1. Open <https://colab.research.google.com> and upload `notebooks/exoplanet_colab.ipynb`.
2. Choose *Runtime → Change runtime type → T4 GPU*.
3. Set the number of stars in Cell 3 and run the cells from top to bottom.
4. Cell 10 downloads the star files for the prototype.

The notebook has not yet been run from start to finish in its current form. The programs in `src/` produced all
published results.

## 8. Rebuild the thesis

Needs Microsoft Word, which fills in the contents pages and makes the PDF.

```powershell
python docs/thesis/make_figures.py
python docs/thesis/build_thesis.py
```

The text is in `docs/thesis/thesis.md`. Tables, numbers and the sentences about them come from the result files.
Changes made in `Thesis_Report.docx` are lost at the next build, so edit `thesis.md`. Three settings are optional:

| Environment variable | Meaning |
| --- | --- |
| `THESIS_CV` | Result folder, default `results/cv_full` |
| `THESIS_DATA` | Dataset used for the figures |
| `THESIS_NAME` | Output name, useful while the document is open in Word |

`python docs/technical/build_docs.py` makes the Word and PDF versions of the technical documentation.

## 9. Solve problems

| Problem | What to do |
| --- | --- |
| `Only N of M stars downloaded` | The network failed. Run the same command again |
| `PermissionError` for `Thesis_Report.docx` | The file is open in Word. Close it or set `THESIS_NAME` |
| `incomplete folds` in the report | A model has not finished all five folds |
| Strange characters in the console | Run `$env:PYTHONIOENCODING = 'utf8'` first |
| The computer is slow during training | Use a smaller `--threads` value or fewer processes |
| Port 8000 is in use | Close the other program, or change `PORT` in `prototype/server.py` |
| `system.joblib` not found | Run `python src/improve.py --rounds 1` before `--predict` |
| `Training is already running` | Only one training can run. Stop it with `auto/STOP` first |
