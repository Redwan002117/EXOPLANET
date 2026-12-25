# Exoplanet Transit Detection

When a planet passes in front of its star, the star dims a little. Most dips that telescopes find are
not planets, though: often two stars eclipse each other. This project learns to tell the difference from
NASA Kepler data and shows why it decided what it did.

Undergraduate thesis project at IUBAT by Kaniz Fatema and Fahim Ferdous.

![ROC curves on unseen stars](docs/thesis/figures/fig_roc.png)

## Results

Every score is measured on stars the model never saw in training. AUC is the chance that a real planet
is ranked above a false positive: 0.5 is guessing, 1.0 is perfect.

| Model, tested on 4,787 stars | AUC | Accuracy |
| --- | --- | --- |
| Average of BiLSTM and XGBoost + measured values | **0.992** | 96.1% |
| XGBoost + measured values | 0.988 | 95.1% |
| Four-view BiLSTM + measured values (our contribution) | 0.987 | 94.9% |
| Dual-view 1D CNN, light curve only | 0.955 | 89.0% |
| XGBoost, 30 features | 0.920 | 84.1% |
| Random Forest, 30 features | 0.915 | 83.3% |

The information matters more than the type of model. With the light curve alone, the networks clearly beat the tree
models. With the same measured values, the BiLSTM and XGBoost cannot be separated.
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

The quickest look: download and double-click
[exoplanet_dashboard_single_file.html](prototype/exoplanet_dashboard_single_file.html). It needs no installation.

To analyse other stars too, download the project (**Code > Download ZIP**), choose **Extract All**, and double-click
`start_dashboard.cmd` (Windows). On a new computer it asks once, then installs Python and the packages it needs by
itself: a download of about 300 MB. If Python and the packages are there already, you can also start the server yourself:

```powershell
python prototype/server.py
```

Open <http://localhost:8000/exoplanet_prototype.html> and double-click a star. To analyse another Kepler star, type its KOI
number; the server downloads its light curve and runs the models.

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
| `saved_models/improved/` | Four models with further training after the thesis, used by the web page (97.1% accuracy on 965 test stars) |
| `saved_models/final/` | Models behind the thesis results; the web page shows the best of them for comparison |
| `saved_models/`, `logs/` | Other files there: models and records of the first 60-star run |
| `archive/` | Earlier documents and notebooks, kept for reference |
| `data/`, `auto/` | Created on your computer by the programs; not in git |

## Data and credits

Light curves come from the [Mikulski Archive for Space Telescopes](https://archive.stsci.edu/kepler/), labels and
star properties from the [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/). The two-view CNN
follows AstroNet (Shallue and Vanderburg, 2018). The thesis lists all references.
