# Technical Documentation

How the programs work, what they read and write, and why they were built this way. For step-by-step instructions, see the user guide.

## 1. Overview

| Stage | Program | Output |
| --- | --- | --- |
| Data | `build_dataset.py`, `transit_views.py` | `data/*.npz` |
| Model | `oe_bilstm.py`, `pipeline.py` | trained networks |
| Evaluation | `evaluate_models.py`, `learning_curve.py`, `run_full.sh` | `results/<folder>/*.npz`, `report.md` |
| Retraining | `keep_training.py`, `improve.py` | `auto/` |
| Presentation | `docs/thesis/`, `prototype/` | thesis, web page |

`pipeline.py` is the command-line form of the first notebook. The evaluation uses its 30 features and its CNN; its own training results are superseded.

## 2. Data

### 2.1 Sources

| Data | Source |
| --- | --- |
| Signal list and verdict | NASA Exoplanet Archive, table `cumulative`, through the TAP service |
| Light curves and centre of light | Kepler long-cadence files on the public MAST mirror |
| Star radius and temperature | Kepler DR25 stellar catalogue, `q1_q17_dr25_stellar` |

### 2.2 Selection

Both classes pass the same rules: a period of 0.5 to 100 days, signal-to-noise of at least 10, and a transit shorter than 20% of the period. Only `CONFIRMED` (1) and `FALSE POSITIVE` (0) in `koi_disposition` are used. Candidates are left out because their answer is unknown. One signal is kept per star, so a star can never be in both training and test data.

Star values must come from the DR25 catalogue. The signal list mixes catalogues and contains Sun-like placeholders that occur only for false positives, which would give the answer away. Stars with placeholders are removed.

### 2.3 Processing

- Flagged measurements are removed and every quarter is divided by its median.
- A Savitzky-Golay filter removes slow changes. The transit and the point half an orbit later are hidden from the filter; otherwise it removed about 40% of a secondary eclipse in our tests.
- The curve is folded so that the transit is at phase 0.5 and reduced to 2,000 points.
- Four views of 101 points are cut, each five transit durations wide, and divided by the depth of the primary transit.

### 2.4 Dataset file

For N stars, the `.npz` file contains:

| Name | Shape | Contents |
| --- | --- | --- |
| `ids`, `kepid` | N | Signal name and star number |
| `y` | N | 1 planet, 0 false positive |
| `durfrac` | N | Transit duration divided by period |
| `flux` | N × 2000 | Folded light curve |
| `views` | N × 4 × 101 | Primary, odd, even, secondary |
| `scalars` | N × 8 | Measured values, listed below |

| Column | Measured value |
| --- | --- |
| 0 to 2 | Logarithm of depth, period and duration |
| 3 and 4 | Movement of the centre of light: significance and size |
| 5 to 7 | Star radius, star temperature, size of the transiting object |

The columns are shifted by fixed constants. Nothing is fitted to the data, so no information leaks from test stars. The movement of the light compares each transit with the points just before and after it and combines the result per quarter.

## 3. Models

### 3.1 XGBoost and Random Forest

Both read 30 features of the folded curve. XGBoost uses 400 trees, depth 5 and learning rate 0.02; the Random Forest uses 400 trees. In the `_fixed` and later variants, the odd-even and secondary features are measured on the diagnostic views, because odd and even transits cannot be separated after folding. The `_full` variants add the eight measured values.

### 3.2 Dual-view 1D CNN

One branch reads the complete folded curve and the other a close-up of 200 points. Both use three convolutional layers and two residual blocks. An attention gate weights the joined result. The network has 189,106 parameters.

### 3.3 Four-view BiLSTM

One bidirectional LSTM with 32 units per direction reads all four views with the same weights. Attention pooling gives one vector per view. The classifier receives the primary vector, the absolute difference between odd and even, the secondary vector and the measured values. The model with all measured values has 15,779 parameters.

### 3.4 Training of the networks

| Setting | BiLSTM | CNN |
| --- | --- | --- |
| Optimiser | AdamW | AdamW |
| Learning rate | 0.002 | 0.0005 |
| Batch size | 32 | 16 |
| Epochs | up to 80, stops after 15 without improvement | same |
| Augmentation | noise, reversal in time | noise |
| Loss | cross-entropy with equal total weight per class | same |

### 3.5 Variants with all information

`rf_full`, `xgb_all`, `rf_all` and `cnn_full` give every sub-model the same information as the BiLSTM. In `xgb_all` and `rf_all`, each view is averaged to 20 steps. `cnn_full` (`fusion_cnn.py`) adds an encoder for the four views and the measured values to the dual-view CNN.

## 4. Evaluation

- Five folds, repeated three times with different divisions. All models use the same folds.
- 15% of the training part chooses the stopping epoch. The test part is never used for a choice.
- The threshold is always 0.5.
- Two models are compared by a paired bootstrap over stars with 2,000 samples. If the 95% interval of the AUC difference contains zero, the difference is not proven.

Each result file holds `p` (repeats × stars, the planet probability), `y` and `ids`. The star order is the order of the dataset. Files named `model__0.npz` contain a single fold.

`results/koi_false_positive_flags.csv` holds NASA's reasons for rejecting a signal. It is used only to analyse errors. These flags must never become model inputs, because they contain the answer.

## 5. Automatic retraining

A hash of the star number assigns every star permanently to one group:

| Group | Share | Use |
| --- | --- | --- |
| dev | 65% | Training, search for settings, weights of the combined system |
| gate | 15% | Decides whether a new model is accepted |
| test | 20% | Reported only |

| File in `auto/` | Contents |
| --- | --- |
| `improve/study.db` | Every tested setting (Optuna) |
| `improve/<model>.joblib` | Sub-model in use |
| `improve/system.joblib` | Weights of the combined system |
| `improve/history.jsonl` | One line per turn: settings tried, scores, decision |
| `training.lock` | Prevents two trainings at the same time |

Each turn continues the stored search for one sub-model. Better settings are trained again, and the result is accepted only if it wins in at least 95% of 2,000 bootstrap samples of the gate stars. Rejected settings are not trained again, so luck cannot let them in later. The networks search with three programs at once. A sub-model that has not yet been retrained after a change of the data stays in the combined system. A logistic regression combines the four sub-models; it learns their weights from predictions on development stars that each sub-model had not seen. The gate is used many times, so its scores become slightly optimistic. The test score is the one to quote.

Since 25 December 2026 all four sub-models also read the 11 checks of `vetting.py`, stored as `checks` in `data/kepler_full.npz`:

- **From the light curve (9):** strength of the signal, number of transits, odd/even difference in units of its error, the strongest other dip in the orbit with its size and place, change from transit to transit, V shape, and length of the transit for this star.
- **From NASA's list of signals (2):** whether a signal on another star repeats at the same times, and how much deeper that one is. Only times and depths are read, never a label. NASA rejects some signals with a similar comparison, so part of the gain comes from repeating a known test, and it works only for signals in that list.

The thesis models do not use these checks. The dashboard does.

`auto_train.py` is the earlier version for the BiLSTM only.

## 6. Prototype

The page is a single HTML file that needs no framework. `prototype/server.py` answers the local computer only.

| Address | Answer |
| --- | --- |
| `/stars` | All star files in `results/stars/` |
| `/analyze?koi=K00069.01` | Downloads the star, prepares it as in the thesis, scores and explains it (`src/dashboard.py`) |
| `/nasa-proxy?url=...` | Forwards a request to `exoplanetarchive.ipac.caltech.edu` only |

Requests that come from another website or use another host name are refused.

`saved_models/improved/` is a fixed copy of the models of section 5: three versions each of XGBoost, Random Forest, BiLSTM and CNN, one for each fold of the dev stars.

| File | Contents |
| --- | --- |
| `system.json` | Weights of the logistic regression, settings of the sub-models |
| `rf.npz` | The trees as plain numbers, so that they do not depend on the version of scikit-learn |
| `stars.csv` | Group of every star, the version that never saw it, and its scores |
| `metrics.json` | Scores on the 965 test stars, including the best system of the thesis on the same stars. `cv_f1_std` is the bootstrap spread of F1. |

A dev star is scored by the one version that never saw it, any other star by the average of all three. This also holds for another signal of a dev star. The thesis system (`saved_models/final/`: BiLSTM and XGBoost with measured values) uses the one of its five versions that never saw the star. `--models` refuses to copy sub-models that are older than the data.

| Field in a star file | Contents |
| --- | --- |
| `id`, `label`, `origin` | Star, archive label (`unknown` for a candidate), and where the scores come from |
| `verdict` | Combined system |
| `model_preds` | Score and verdict of each model, and of the best system of the thesis |
| `flux` | Folded curve, 2,000 points |
| `local` | Close-up of the CNN with Grad-CAM |
| `views` | The four views with the attention of the BiLSTM |
| `shap` | Largest SHAP values of XGBoost; the 20 steps of a view are added up |
| `models`, `cnn`, `bilstm` | Scores of the models on the 965 test stars |
| `star_params` | NASA's values |

To take over the present models: `python src/dashboard.py --models --export --single-file`. To make the thesis models again: `python src/evaluate_models.py --model oe_full --repeats 1 --save-models saved_models/final` (also `nb_cnn`, `xgb_fixed`, `xgb_full`), then `python src/dashboard.py --tables`. The last option writes `prototype/exoplanet_dashboard_single_file.html`: the same page with the star files compressed (gzip, base64) inside it. Run it again after every change to the page or the star files; a test checks this. Files of the Colab notebook (`flux400`, `gradcam400`) still open and are marked as older results. The archive label is never shown as a prediction.

## 7. Known limits

- Tested on Kepler only. TESS files can be read, but no accuracy was measured.
- Some archive labels rely on tests similar to our inputs.
- The probabilities are not calibrated.
- The programs were tested on Windows 11 with Python 3.14.
