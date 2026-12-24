# Exoplanet Transit Detection

When a planet passes in front of its star, the star dims a little. Most dips that telescopes find are
not planets, though: often two stars eclipse each other. This project learns to tell the difference from
NASA Kepler data and shows why it decided what it did.

Undergraduate thesis project at IUBAT by Kaniz Fatema and Fahim Ferdous.

![ROC curves on unseen stars](docs/thesis/figures/fig_roc.png)

## Results

Every score is measured on stars the model never saw in training. AUC is the chance that a real planet
is ranked above a false positive: 0.5 is guessing, 1.0 is perfect.

| Model | AUC, 600 stars | Accuracy |
| --- | --- | --- |
| Average of BiLSTM and XGBoost | **0.956** | 86.8% |
| Four-view BiLSTM (our contribution) | 0.938 | 86.2% |
| Dual-view 1D CNN | 0.933 | 86.6% |
| XGBoost, 30 features | 0.911 | 84.6% |
| Random Forest, 30 features | 0.899 | 82.8% |

A second experiment on **4,787 stars** is still running. XGBoost with all measured values has finished with
an AUC of **0.988**. The other models are not complete, so that comparison is not final.
[RESULTS.md](RESULTS.md) has the details and the limits of these numbers.

## Quick start

Tested with Python 3.14 on Windows 11; other versions have not been tried. No GPU is required.

```powershell
git clone https://github.com/Redwan002117/EXOPLANET.git
cd EXOPLANET
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest tests
```

Try it on a small set: 20 planets and 20 false positives, enough to see that everything works but far
too few for a meaningful score.

```powershell
python src/build_dataset.py --per-class 20 --out data/small.npz
python src/evaluate_models.py --model xgb_full --data data/small.npz --out results/small
python src/evaluate_models.py --report --out results/small
```

See the prototype with real saved results:

```powershell
python prototype/server.py
```

Open <http://localhost:8000/exoplanet_prototype.html> and drag files from `results/stars/` into the left sidebar.

## Documentation

| Document | Read it to |
| --- | --- |
| [User guide](docs/USER_GUIDE.md) | Install, train, test one star, use the prototype and fix problems |
| [Technical documentation](docs/technical/Technical_Documentation.md) | Understand the data, models, evaluation and file formats |
| [Results](RESULTS.md) | See all scores and what they do not prove |
| [Thesis](docs/thesis/Thesis_Report.pdf) | Read the full study |

## How it works

1. Download Kepler light curves and NASA's verdict for each signal.
2. Remove slow changes of the star, then fold the curve on the orbital period.
3. Cut four views: all transits, odd transits, even transits, and half an orbit later.
4. Measure the signal: depth, period, duration, movement of the centre of light, star radius and temperature.
5. Classify with XGBoost, a 1D CNN and the BiLSTM, and compare them on the same unseen stars.
6. Explain the decision with SHAP, Grad-CAM and attention maps.

## Folders

| Path | Contents |
| --- | --- |
| `src/` | All programs; run them from the project folder |
| `notebooks/` | Google Colab version |
| `prototype/` | Web page for viewing results, and its local server |
| `docs/` | Guides, thesis and slides |
| `results/` | Saved predictions, reports and per-star files |
| `tests/` | Automatic checks |
| `saved_models/`, `logs/` | Models and records of the first 60-star run |
| `archive/` | Earlier documents and notebooks, kept for reference |
| `data/`, `auto/` | Created on your computer by the programs; not in git |

## Data and credits

Light curves come from the [Mikulski Archive for Space Telescopes](https://archive.stsci.edu/kepler/), labels and
star properties from the [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/). The two-view CNN
follows AstroNet (Shallue and Vanderburg, 2018). The thesis lists all references.
