"""Draw every figure of the thesis from saved predictions and real light curves.

    python docs/thesis/make_figures.py               # all
    python docs/thesis/make_figures.py results shap  # only some
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT); sys.path.insert(0, 'src')
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

OUT = 'docs/thesis/figures'
DATA, CV = os.environ.get('THESIS_DATA', 'data/kepler_full.npz'), os.environ.get('THESIS_CV', 'results/cv_full')
BLUE, ORANGE, AQUA, YELLOW, INK, GREY, GRID = '#257de0', '#f47230', '#00b894', '#f2a600', '#191919', '#666666', '#e7e7e7'
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 11, 'axes.edgecolor': '#c2c2c2', 'axes.labelcolor': GREY,
                     'xtick.color': GREY, 'ytick.color': GREY, 'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .7, 'axes.axisbelow': True, 'legend.frameon': False, 'savefig.dpi': 220})


def facts(**kw):
    """Remember numbers that the thesis text quotes about a figure."""
    import json
    f = f'{OUT}/facts_{sys._getframe(1).f_code.co_name}.json'
    json.dump({**(json.load(open(f)) if os.path.exists(f) else {}), **kw}, open(f, 'w'), indent=1)


def save(name):
    plt.savefig(f'{OUT}/{name}.png', bbox_inches='tight', facecolor='white'); plt.close(); print('wrote', name)


# ── diagrams ────────────────────────────────────────────────────────────────
def canvas(w, h):
    f, a = plt.subplots(figsize=(w, h)); a.set_xlim(0, w); a.set_ylim(0, h); a.axis('off'); return a


def box(a, x, y, w, h, text, fill='white', edge=INK, size=10, bold=False):
    a.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0,rounding_size=.07', fc=fill, ec=edge, lw=1.1))
    a.text(x, y, text, ha='center', va='center', fontsize=size, weight='bold' if bold else 'normal', linespacing=1.25)


def arrow(a, *pts, label=None):
    for p, q in zip(pts[:-2], pts[1:-1]):
        a.plot([p[0], q[0]], [p[1], q[1]], color=INK, lw=1.1)
    a.annotate('', pts[-1], pts[-2], arrowprops=dict(arrowstyle='-|>', color=INK, lw=1.1, shrinkA=0, shrinkB=0))
    if label:
        a.text((pts[0][0] + pts[1][0]) / 2, (pts[0][1] + pts[1][1]) / 2 + .1, label, ha='center', fontsize=9, color=GREY)


TINT, TINT2 = '#e9f2fd', '#fdeee6'


def flowchart():
    a = canvas(6.4, 3.5); w, h = 1.36, .72
    box(a, .72, 2.95, w, h, 'Data acquisition\n(NASA archive)', TINT); box(a, 2.37, 2.95, w, h, 'Preprocessing\n(detrend, fold)', TINT)
    box(a, 4.02, 2.95, w, h, 'Features and\nfour views', TINT); box(a, 5.67, 2.95, w, h, 'Grouping by star,\n5-fold split', TINT)
    for x in (1.4, 3.05, 4.7):
        arrow(a, (x, 2.95), (x + .29, 2.95))
    box(a, 1.2, 1.55, 1.6, h, 'XGBoost\n+ SHAP', TINT2); box(a, 3.2, 1.55, 1.6, h, '1D CNN\n+ Grad-CAM', TINT2); box(a, 5.2, 1.55, 1.6, h, 'BiLSTM\n+ attention', TINT2)
    a.plot([1.2, 5.67], [2.2, 2.2], color=INK, lw=1.1); a.plot([5.67, 5.67], [2.59, 2.2], color=INK, lw=1.1)
    for x in (1.2, 3.2, 5.2):
        arrow(a, (x, 2.2), (x, 1.91)); a.plot([x, x], [1.19, .92], color=INK, lw=1.1)
    a.plot([1.2, 5.2], [.92, .92], color=INK, lw=1.1)
    box(a, 1.75, .36, 2.2, .6, 'Evaluation on unseen stars', TINT); box(a, 4.65, .36, 2.2, .6, 'JSON export and\ninteractive prototype', TINT)
    arrow(a, (1.75, .92), (1.75, .66)); arrow(a, (4.65, .92), (4.65, .66)); save('fig_flowchart')


def cnn_diagram():
    a = canvas(5.6, 5.0); w = 2.3
    for x, t, s in ((1.4, 'Global view\n1 × 2000', '128 × 125'), (4.2, 'Local view (transit zoom)\n1 × 200', '128 × 12')):
        box(a, x, 4.65, w, .55, t, TINT)
        box(a, x, 3.72, w, .62, 'Conv1d (32, k = 7), pool 4\n+ residual block'); box(a, x, 2.82, w, .62, 'Conv1d (64, k = 5), pool 4\n+ residual block')
        box(a, x, 1.92, w, .62, f'Conv1d (128, k = 3)\noutput {s}', TINT2)
        for y0, y1 in ((4.375, 4.03), (3.41, 3.13), (2.51, 2.23)):
            arrow(a, (x, y0), (x, y1))
        arrow(a, (x, 1.61), (x, 1.33))
    box(a, 2.8, 1.03, 5.1, .6, 'Average pooling, joined to 192 values,\nreweighted by an attention gate')
    arrow(a, (2.8, .73), (2.8, .53)); box(a, 2.8, .27, 5.1, .5, 'Dense 64, dropout 0.4, softmax: planet or false positive', TINT); save('fig_cnn')


def bilstm_diagram():
    a = canvas(6.4, 4.7); xs = (.8, 2.4, 4.0, 5.6)
    for x, t in zip(xs, ('Primary view\n(all transits)', 'Odd transits', 'Even transits', 'Secondary view\n(half an orbit later)')):
        box(a, x, 4.35, 1.42, .56, t, TINT); arrow(a, (x, 4.07), (x, 3.77))
    box(a, 3.2, 3.42, 6.25, .68, 'One shared encoder: bidirectional LSTM (32 units each way) + attention pooling\n101 time steps in, 64 values out, the same weights for all four views', TINT2)
    for x in xs:
        arrow(a, (x, 3.08), (x, 2.75) if x in (.8, 5.6) else (x, 2.75))
    box(a, .8, 2.45, 1.42, .58, 'Transit shape\n(64)'); box(a, 3.2, 2.45, 3.02, .58, '| odd − even |: mismatch (64)'); box(a, 5.6, 2.45, 1.42, .58, 'Secondary\n(64)')
    a.plot([.8, .8, 5.6, 5.6], [2.16, 1.88, 1.88, 2.16], color=INK, lw=1.1); a.plot([3.2, 3.2], [2.16, 1.88], color=INK, lw=1.1)
    box(a, 4.95, 1.28, 2.6, .74, 'Measured values: depth, period,\nduration, centre of light,\nstar radius, temperature', TINT, size=9)
    box(a, 1.9, 1.28, 2.5, .6, 'Joined vector'); arrow(a, (1.9, 1.88), (1.9, 1.58)); arrow(a, (3.65, 1.28), (3.15, 1.28))
    arrow(a, (1.9, .98), (1.9, .67)); box(a, 1.9, .38, 3.6, .56, 'Dense 32, dropout 0.3, softmax:\nplanet or false positive', TINT); save('fig_bilstm')


def labelling():
    a = canvas(5.6, 4.9)
    box(a, 2.8, 4.6, 3.4, .5, 'KOI table of the NASA Exoplanet Archive', TINT)
    box(a, 2.8, 3.72, 4.4, .66, 'Same cuts for both classes: period 0.5 to 100 days,\nsignal-to-noise at least 10, one signal per star')
    box(a, 2.8, 2.86, 4.4, .5, 'Star radius and temperature really measured?')
    a.add_patch(Polygon([(2.8, 2.35), (4.2, 1.85), (2.8, 1.35), (1.4, 1.85)], fc='white', ec=INK, lw=1.1)); a.text(2.8, 1.85, 'NASA\ndisposition?', ha='center', va='center', fontsize=10)
    for p, q in ((4.35, 4.05), (3.39, 3.11), (2.61, 2.35)):
        arrow(a, (2.8, p), (2.8, q))
    box(a, .8, .75, 1.5, .55, 'CONFIRMED:\nplanet (1)', TINT2); box(a, 2.8, .75, 1.7, .55, 'FALSE POSITIVE:\nnot a planet (0)', TINT2); box(a, 4.8, .75, 1.5, .55, 'CANDIDATE:\nnot used')
    arrow(a, (1.4, 1.85), (.8, 1.85), (.8, 1.025)); arrow(a, (4.2, 1.85), (4.8, 1.85), (4.8, 1.025)); arrow(a, (2.8, 1.35), (2.8, 1.025)); save('fig_labels')


# ── real light curves ───────────────────────────────────────────────────────
def star(koi):
    import build_dataset as bd
    r = bd.fetch_table(firm_only=False).set_index('kepoi_name').loc[koi]
    z = np.load(f'data/raw_q10/{int(r.kepid)}.npz'); return r, z['t'], z['f'].astype(float)


def preprocessing(koi='K00069.01'):
    from transit_views import detrend, phase_fold
    r, t, f = star(koi); d = detrend(t, f, r.koi_period, r.koi_time0bk, r.koi_duration / 24)
    p, y = phase_fold(t, d, r.koi_period, r.koi_time0bk)
    x = np.arange(len(y)) / len(y) if len(np.shape(p)) == 0 or len(p) != len(y) else p
    fig, ax = plt.subplots(3, 1, figsize=(6.2, 5.6)); m = t < t[0] + 90
    for a, yy, title in ((ax[0], f, '(a) Downloaded light curve, first 90 days'), (ax[1], d, '(b) After detrending: slow trends removed, transits kept')):
        a.plot(t[m], (yy[m] - 1) * 1e6, '.', ms=1.4, color=BLUE, rasterized=True); a.set_title(title, loc='left', fontsize=11); a.set_ylabel('Flux change (ppm)')
        a.set_xlabel('Time (BKJD, days)')
    ax[2].plot(x, (y - np.median(y)) * 1e6, '.', ms=2, color=BLUE); ax[2].set_title('(c) Folded on the orbital period: the transit sits at phase 0.5', loc='left', fontsize=11)
    ax[2].set_xlabel('Orbital phase'); ax[2].set_ylabel('Flux change (ppm)'); plt.tight_layout(); save('fig_preprocessing')


def views(planet='K00069.01', fp='K06350.01'):
    z = np.load(DATA); ids = list(z['ids']); x = np.linspace(-2.5, 2.5, 101)
    fig, ax = plt.subplots(2, 4, figsize=(6.4, 3.5), sharex=True, sharey=True)
    for i, (k, c, lab) in enumerate(((planet, BLUE, 'Confirmed planet'), (fp, ORANGE, 'False positive'))):
        for j, n in enumerate(('Primary', 'Odd transits', 'Even transits', 'Secondary')):
            a = ax[i, j]; a.plot(x, z['views'][ids.index(k)][j], color=c, lw=1.6); a.set_ylim(-1.7, .7)
            if i == 0: a.set_title(n, fontsize=11)
            if i == 1: a.set_xlabel('Durations')
        ax[i, 0].set_ylabel(f'{lab}\n{k}\nflux / depth')
    plt.tight_layout(); save('fig_views')


# ── results ─────────────────────────────────────────────────────────────────
sys.path.insert(0, 'docs/thesis')
COLOURS = dict(rf='#00a383', xgb=ORANGE, cnn='#c2418f', bi=BLUE, xgbm=YELLOW)


def results():
    from sklearn.metrics import roc_curve
    from results_text import load_results, METRICS, ABLATION
    r = load_results(CV); fig, a = plt.subplots(figsize=(5, 4.4)); short = dict(rf='Random Forest', xgb='XGBoost', cnn='Dual-view 1D CNN', bi='BiLSTM (proposed)', xgbm='XGBoost + measured values', blend='Average of the last two')
    for k, lab in short.items():
        y, P = r[k]['y'], r[k]['P']; fp, tp, _ = roc_curve(np.tile(y, len(P)), P.ravel())
        a.plot(fp, tp, color=COLOURS.get(k, INK), lw=2, ls='--' if k == 'blend' else '-', label=f"{lab} ({r[k]['m']['AUC']:.3f})")
    a.set_xlim(-.005, .4); a.set_ylim(.6, 1.005); a.set_xlabel('False positive rate'); a.set_ylabel('True positive rate (recall)')
    a.legend(title='Model (AUC)', loc='center left', bbox_to_anchor=(1.02, .5), alignment='left', fontsize=10); a.set_aspect('equal'); save('fig_roc')

    fig, a = plt.subplots(figsize=(6.3, 3.5))
    for i, k in enumerate(COLOURS):
        m = [r[k]['m'][q] for q in METRICS]; b = a.bar(np.arange(len(m)) + (i - 2) * .175, m, .155, color=COLOURS[k], label=short[k])
        for q, v in zip(b, m):
            a.text(q.get_x() + q.get_width() / 2, v + .012, f'{v:.2f}'.lstrip('0'), ha='center', fontsize=6.3, color=INK)
    a.set_xticks(range(len(METRICS)), METRICS); a.set_ylim(0, 1.08); a.set_ylabel('Score on unseen stars'); a.grid(axis='x', visible=False)
    a.legend(ncol=3, loc='upper center', bbox_to_anchor=(.5, 1.24), fontsize=9.5, columnspacing=1.2, handlelength=1.1); save('fig_comparison')

    fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.7), sharey=True)
    for a, k in zip(ax, ('xgb', 'bi', 'blend')):
        y, P = r[k]['y'], r[k]['P']; M = np.array([[((P >= .5)[:, y == t] == p).mean() for p in (0, 1)] for t in (0, 1)])
        a.imshow(M, cmap='Blues', vmin=0, vmax=1.15); a.grid(False); a.set_title(short[k], fontsize=11)
        for i in (0, 1):
            for j in (0, 1):
                a.text(j, i, f'{100 * M[i, j]:.1f}%', ha='center', va='center', fontsize=12, color='white' if M[i, j] > .6 else INK)
        a.set_xticks([0, 1], ['False\npositive', 'Planet'], fontsize=9.5); a.set_yticks([0, 1], ['False\npositive', 'Planet'], fontsize=9.5); a.tick_params(length=0)
        for q in a.spines.values(): q.set_visible(False)
    ax[0].set_ylabel('True class'); ax[1].set_xlabel('Predicted class'); fig.tight_layout(); save('fig_confusion')

    rows = [(k, l) for k, l in ABLATION if k in r][::-1]; fig, a = plt.subplots(figsize=(6.2, .42 * len(rows) + .8)); lo = min(r[k]['auc'].min() for k, _ in rows)
    for i, (k, _) in enumerate(rows):
        s = r[k]['auc']; a.plot(s.mean(), i, 'o', ms=9, color=BLUE); a.plot([s.min(), s.max()], [i, i], color=BLUE, lw=2)
        a.text(s.max() + .002, i, f'{s.mean():.3f}', va='center', fontsize=10)
    a.set_yticks(range(len(rows)), [l for _, l in rows]); a.set_ylim(-.6, len(rows) - .4); a.set_xlim(lo - .01, 1.005); a.set_xlabel('AUC on unseen stars (dot: mean, line: range of three repeats)')
    a.grid(axis='y', visible=False); save('fig_ablation')

    import json
    if os.path.exists(f'{CV}/learning_curve.json'):
        L = json.load(open(f'{CV}/learning_curve.json')); n = [q['stars'] for q in L]; fig, a = plt.subplots(figsize=(5.4, 3.2))
        for i, (k, l, c, m) in enumerate((('bilstm', 'BiLSTM', BLUE, 'o'), ('xgb', 'XGBoost', ORANGE, 's'), ('average', 'Average', INK, '^'))):
            a.errorbar(n, [q[k] for q in L], [q['sd'][i] for q in L], color=c, marker=m, ms=5.5, lw=2, capsize=3, elinewidth=1, label=l)
        a.set_xscale('log'); a.set_xticks(n, [f'{q:,}' for q in n]); a.minorticks_off(); a.set_xlabel('Training stars'); a.set_ylabel('AUC on the same test stars'); a.legend(loc='lower right'); save('fig_curve')


def _split(y):
    from sklearn.model_selection import train_test_split
    i = np.arange(len(y)); dev, te = train_test_split(i, test_size=.2, stratify=y, random_state=1); tr, va = train_test_split(dev, test_size=.15, stratify=y[dev], random_state=1)
    return tr, va, te


def shap_plot():
    import shap
    from pipeline import extract_features
    from xgboost import XGBClassifier
    z = np.load(DATA); y = z['y']; fe = [extract_features(f) for f in z['flux']]
    for d, v in zip(fe, z['views']):
        _, o, e, s = np.median(v[:, 46:55], axis=1); d.update(even_odd_diff=abs(o - e), secondary_ratio=-s, secondary_depth=-s * d['transit_depth'])
    n = list(fe[0]); F = np.array([list(d.values()) for d in fe]); tr, va, te = _split(y); idx = np.r_[tr, va]
    m = XGBClassifier(n_estimators=400, max_depth=5, learning_rate=.02, subsample=.8, colsample_bytree=.7, min_child_weight=3, reg_lambda=2., random_state=0, n_jobs=2).fit(F[idx], y[idx])
    sv = shap.TreeExplainer(m).shap_values(F[te]); plt.figure(); shap.summary_plot(sv, F[te], feature_names=n, max_display=12, show=False, plot_size=(6.2, 4.6))
    top = np.argsort(-np.abs(sv).mean(0))[:6]; print('SHAP top:', [(n[i], round(float(np.abs(sv[:, i]).mean()), 3)) for i in top])
    for i in top: print('  ', n[i], 'high value pushes towards', 'planet' if np.corrcoef(F[te][:, i], sv[:, i])[0, 1] > 0 else 'false positive')
    facts(top=[n[i] for i in top], up=[bool(np.corrcoef(F[te][:, i], sv[:, i])[0, 1] > 0) for i in top], stars=len(te))
    save('fig_shap')


def networks(koi=None):
    """Train one CNN and one BiLSTM on a fixed split; explain stars neither has seen."""
    import torch
    import oe_bilstm as oe
    from evaluate_models import cnn_scale
    from pipeline import DualViewCNN, extract_local_view
    from sklearn.metrics import roc_auc_score
    torch.set_num_threads(3); z = np.load(DATA); y = z['y']; ids = z['ids']; tr, va, te = _split(y)
    torch.manual_seed(1); sc = z['scalars'][:, np.isfinite(z['scalars']).all(0)]; X = (z['views'], sc); m, h = oe.fit(oe.OddEvenBiLSTM(n_scalars=sc.shape[1]), X, y, tr, va, augment=oe.augment_views, seed=1)
    p = oe.predict(m, *[x[te] for x in X]); print('BiLSTM test AUC', round(roc_auc_score(y[te], p), 3), 'epochs', len(h), list(h[0]))
    k1, k2 = [k for k in h[0] if 'loss' in k][:2]; ep = np.arange(1, len(h) + 1); best = int(np.argmin([d[k2] for d in h])) + 1
    fig, a = plt.subplots(figsize=(5.6, 3.1)); a.plot(ep, [d[k1] for d in h], color=BLUE, lw=2, label='Training loss'); a.plot(ep, [d[k2] for d in h], color=ORANGE, lw=2, label='Validation loss')
    a.axvline(best, color=GREY, lw=1, ls=':'); a.text(best - .5, a.get_ylim()[1] * .8, f'kept weights: epoch {best}', fontsize=9.5, color=GREY, va='top', ha='right'); a.set_xlabel('Epoch'); a.set_ylabel('Cross-entropy loss'); a.legend(); save('fig_training')

    pl = te[(y[te] == 1) & (p > .9)]; pl = pl[np.argsort(z['scalars'][pl, 0])[-6]]
    c = [i for i, q in zip(te, p) if y[i] == 0 and q < .1 and np.median(z['views'][i, 3, 46:55]) < -.25]; fpn = c[0]
    at = m.attention(torch.as_tensor(z['views'][[pl, fpn]])).numpy(); x = np.linspace(-2.5, 2.5, 101)
    fig, ax = plt.subplots(2, 2, figsize=(6.4, 4), sharex=True, sharey=True)
    for i, (k, lab) in enumerate(((pl, 'planet'), (fpn, 'false positive'))):
        for j, (v, n) in enumerate(((0, 'primary view'), (3, 'secondary view'))):
            a = ax[i, j]; w = at[i, v]; a.imshow(w[None], aspect='auto', extent=(-2.5, 2.5, -1.9, .9), cmap='Oranges', vmin=0, vmax=at.max() * 1.3, zorder=0)
            a.plot(x, z['views'][k][v], color=BLUE, lw=1.7); a.set_ylim(-1.9, .9); a.grid(False); a.set_title(f'{ids[k]} ({lab}), {n}', fontsize=10, loc='left')
            if j == 0: a.set_ylabel('Flux / depth')
            if i == 1: a.set_xlabel('Transit durations from centre')
    plt.tight_layout(); save('fig_attention'); print('attention stars', ids[pl], ids[fpn], 'P(planet)', p[list(te).index(pl)].round(3), p[list(te).index(fpn)].round(3))

    loc = np.stack([cnn_scale(extract_local_view(f, width=float(np.clip(4 * d, .01, 1)))) for f, d in zip(z['flux'], z['durfrac'])])
    C = (np.stack([cnn_scale(f) for f in z['flux']])[:, None], loc[:, None]); torch.manual_seed(1)
    cnn, _ = oe.fit(DualViewCNN(), C, y, tr, va, augment=lambda *xs: [q + torch.randn_like(q) * .03 for q in xs], seed=1, lr=5e-4, batch=16)
    q = oe.predict(cnn, *[v[te] for v in C]); print('CNN test AUC', round(roc_auc_score(y[te], q), 3)); cnn.eval(); cam = {}
    cnn.local_enc.layer3.register_forward_hook(lambda _, __, o: cam.update(o=o) or o.retain_grad())
    k = int(pl); cnn(*[torch.as_tensor(v[[k]]) for v in C])[0, 1].backward(); o = cam['o']; g = torch.relu((o.grad.mean(-1, keepdim=True) * o).sum(1))[0].detach().numpy()
    g = np.interp(np.linspace(0, 1, 200), np.linspace(0, 1, len(g)), g); g /= max(g.max(), 1e-9); half = min(4 * z['durfrac'][k], 1) / 2; x = .5 + np.linspace(-half, half, 200)
    fig, a = plt.subplots(figsize=(6.2, 3)); im = a.imshow(g[None], aspect='auto', extent=(x[0], x[-1], C[1][k, 0].min() - .15, C[1][k, 0].max() + .15), cmap='Oranges', vmax=1.3, vmin=0)
    a.plot(x, C[1][k, 0], color=BLUE, lw=1.5); a.grid(False); a.set_xlabel('Orbital phase'); a.set_ylabel('Flux / depth'); a.set_title(f'{ids[k]} (planet), CNN probability {q[list(te).index(k)]:.2f}', loc='left', fontsize=11)
    b = plt.colorbar(im, ticks=[0, 1]); b.set_label('Grad-CAM importance'); inside = np.abs(x - .5) < z['durfrac'][k] / 2
    facts(gc_star=str(ids[k]), gc_p=float(q[list(te).index(k)]), gc_in=float(g[inside].sum() / g.sum()), gc_win=float(inside.mean()),
          at_pl=str(ids[pl]), at_fp=str(ids[fpn]), at_pfp=float(p[list(te).index(fpn)]))
    print('Grad-CAM star', ids[k], 'share of importance inside transit', round(float(g[inside].sum() / g.sum()), 2), 'transit is', round(float(inside.mean()), 2), 'of the window'); save('fig_gradcam')


ALL = dict(flowchart=flowchart, cnn=cnn_diagram, bilstm=bilstm_diagram, labels=labelling, preprocessing=preprocessing, views=views, results=results, shap=shap_plot, networks=networks)
if __name__ == '__main__':
    for n in sys.argv[1:] or ALL:
        ALL[n]()
