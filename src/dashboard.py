"""Give the web page real curves, real predictions and their explanations.

    python src/dashboard.py --star K00069.01      # analyse one star and print the scores
    python src/dashboard.py --export              # write the example files in results/stars/
    python src/dashboard.py --single-file         # one HTML file with the example stars inside

The models are those of the thesis: the first repeat of its five-fold cross-validation,
kept in saved_models/final. A star of the thesis is scored by the one model of the five
that never saw it. Any other Kepler star is scored by the average of all five.
"""
import argparse, base64, glob, gzip, json, os, threading
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS, STARS = f'{ROOT}/saved_models/final', f'{ROOT}/results/stars'
PAGE, SINGLE = f'{ROOT}/prototype/exoplanet_prototype.html', f'{ROOT}/prototype/exoplanet_dashboard_single_file.html'
QUARTERS, CACHE = 10, f'{ROOT}/data/raw_q10'
RF, XGB, XGBM, CNN, BI, AVG = NAMES = ('Random Forest', 'XGBoost', 'XGBoost + measured values', 'DualView CNN', 'BiLSTM', 'Average of BiLSTM and XGBoost')
FILES = {XGB: 'xgb_fixed', XGBM: 'xgb_full', CNN: 'nb_cnn', BI: 'oe_full'}
MEASURED = ['signal: depth', 'signal: period', 'signal: duration', 'centre of light: significance', 'centre of light: distance',
            'star: radius', 'star: temperature', 'size of the object']
STAR_COLS = {'koi_period': 'period', 'koi_duration': 'duration', 'koi_depth': 'depth', 'koi_prad': 'prad', 'koi_sma': 'sma', 'koi_teq': 'teq', 'koi_insol': 'insol',
             'koi_impact': 'impact', 'koi_srad': 'srad', 'koi_smass': 'smass', 'koi_steff': 'steff', 'koi_slogg': 'slogg', 'koi_kepmag': 'mag', 'koi_score': 'score', 'ra': 'ra', 'dec': 'dec', 'kepid': 'kepid'}
_lock, _kept = threading.Lock(), {}
steps = {}                                              # KOI -> what its analysis is doing now and has found so far


class NotFound(Exception):
    pass


def once(key, make):
    if key not in _kept:
        _kept[key] = make()
    return _kept[key]


def model(name, k):
    def load():
        path = f'{MODELS}/{FILES[name]}_{k}'
        if name in (XGB, XGBM):
            from xgboost import Booster
            return Booster(model_file=path + '.ubj')
        import torch
        import oe_bilstm as oe
        from pipeline import DualViewCNN
        m = DualViewCNN() if name == CNN else oe.OddEvenBiLSTM(n_scalars=8)
        m.load_state_dict(torch.load(path + '.pt', map_location='cpu', weights_only=True)); return m.eval()
    return once((name, k), load)


def known():
    """The stars of the thesis: which of the five models never saw each of them."""
    return once('stars', lambda: pd.read_csv(f'{MODELS}/stars.csv').set_index('koi'))


def metrics():
    return once('metrics', lambda: json.load(open(f'{MODELS}/metrics.json', encoding='utf8')))


def table():
    """NASA's KOI table. The copy on disk is used when NASA cannot be reached."""
    import io
    import build_dataset as bd
    path = f'{ROOT}/data/koi_table.csv'
    def load():
        cols = sorted(set(bd.COLS.split(',')) | set(STAR_COLS))
        try:
            df = pd.read_csv(io.StringIO(bd._get(bd.TAP, params={'query': f"select {','.join(cols)} from cumulative", 'format': 'csv'}).text))
            os.makedirs(os.path.dirname(path), exist_ok=True); df.to_csv(path, index=False)
        except Exception:
            if not os.path.exists(path):
                raise
            df = pd.read_csv(path)
        return df.set_index('kepoi_name', drop=False)
    return once('table', load)


def gradcam(net, x):
    """Importance of the 200 points of the close-up for the score 'planet' (0 to 1)."""
    import torch
    seen = {}
    h = net.local_enc.layer3.register_forward_hook(lambda _, __, o: seen.update(o=o) or o.retain_grad())
    try:
        net(*[torch.as_tensor(v) for v in x])[0, 1].backward()
    finally:
        h.remove(); net.zero_grad(set_to_none=True)
    o = seen['o']; g = torch.relu((o.grad.mean(-1, keepdim=True) * o).sum(1))[0].detach().numpy()
    g = np.interp(np.linspace(0, 1, 200), np.linspace(0, 1, len(g)), g)
    return g / max(g.max(), 1e-9)


def explain(flux, views, scalars, durfrac, folds, tell=lambda *a, **k: None):
    """Scores and explanations of one star, averaged over the given models."""
    tell('Running XGBoost', .82, 3)
    import torch
    import oe_bilstm as oe
    from evaluate_models import cnn_scale
    from pipeline import extract_features, extract_local_view
    from tabular import features
    from xgboost import DMatrix
    F = features(flux[None], views[None]); names = list(extract_features(flux))
    X = {XGB: F, XGBM: np.hstack([F, scalars[None]])}; p, shap = {}, 0
    for n, x in X.items():
        p[n] = float(np.mean([model(n, k).predict(DMatrix(x))[0] for k in folds]))
    for k in folds:                                     # exact SHAP values, computed by XGBoost itself
        shap = shap + model(XGBM, k).predict(DMatrix(X[XGBM]), pred_contribs=True)[0, :-1] / len(folds)
    tell('Running the CNN', .88, 4, scores=dict(p))
    width = float(np.clip(4 * durfrac, .01, 1)); local = cnn_scale(extract_local_view(flux, width=width))
    C = cnn_scale(flux)[None, None], local[None, None]
    p[CNN] = float(np.mean([oe.predict(model(CNN, k), *C)[0] for k in folds])); cam = np.mean([gradcam(model(CNN, k), C) for k in folds], 0)
    tell('Running the BiLSTM', .94, 5, scores=dict(p))
    B = views[None].astype(np.float32), scalars[None].astype(np.float32)
    p[BI] = float(np.mean([oe.predict(model(BI, k), *B)[0] for k in folds]))
    att = np.mean([model(BI, k).attention(torch.as_tensor(B[0]))[0].numpy() for k in folds], 0)
    p[AVG] = (p[BI] + p[XGBM]) / 2
    top = np.argsort(-np.abs(shap))[:8]
    return p, dict(local=local, width=width, gradcam=cam, attention=att, shap=[dict(feature=(names + MEASURED)[i], val=round(float(shap[i]), 4), pos=bool(shap[i] > 0)) for i in top])


def payload(row, flux, views, scalars, **kw):
    """Everything the page shows about one star."""
    koi, durfrac = row.kepoi_name, row.koi_duration / 24 / row.koi_period
    mine = known().loc[koi] if koi in known().index else None
    p, e = explain(flux, views, scalars, durfrac, [int(mine.fold)] if mine is not None else range(5), **kw)
    if mine is not None:
        p[RF] = float(mine.random_forest)               # its weights are too large to keep; this is its saved test score
    x = .5 + np.linspace(-.5, .5, 200) * e['width']; inside = np.abs(x - .5) < durfrac / 2; t = np.abs(np.linspace(-2.5, 2.5, 101)) < .5
    r = lambda a, n=4: [round(float(v), n) for v in a]
    if mine is not None:
        origin = 'This star belongs to the 4,787 stars of the thesis. It was scored by models that never saw it in training.'
    else:
        origin = 'This star is not one of the 4,787 stars of the thesis. The scores are the average of five models.'
        why = [w for bad, w in ((not .5 <= row.koi_period <= 100, 'its period is outside 0.5 to 100 days'), (not row.koi_model_snr >= 10, 'its signal is weaker than those used in training'),
                                (durfrac >= .2, 'its transit lasts more than 20% of the orbit')) if bad]
        if why:
            origin += ' Treat them with care: ' + ' and '.join(why) + ', so the models were never tested on such a star.'
    M = metrics()
    return dict(
        id=koi, mission='Kepler', final=True, origin=origin,
        label={'CONFIRMED': 'planet', 'FALSE POSITIVE': 'false_positive'}.get(row.koi_disposition, 'unknown'), nPoints=len(flux),
        verdict=dict(model=AVG, prob=round(p[AVG], 4), pred='planet' if p[AVG] >= .5 else 'false'),
        model_preds={n: dict(prob=round(q, 4), pred='planet' if q >= .5 else 'false') for n, q in p.items()},
        models={n: M[n] for n in (RF, XGB, XGBM, AVG)}, cnn=M[CNN], bilstm=M[BI], cnnConf=round(p[CNN], 4), bilstmConf=round(p[BI], 4), xgbConf=round(p[XGB], 4),
        flux=r(flux, 6), local=dict(from_phase=round(x[0], 5), to_phase=round(x[-1], 5), flux=r(e['local'], 3), gradcam=r(e['gradcam'], 3)),
        views={n: dict(flux=r(v, 3), attention=r(a, 5)) for n, v, a in zip(('primary', 'odd', 'even', 'secondary'), views, e['attention'])},
        gradcam_inside=[round(float(e['gradcam'][inside].sum() / max(e['gradcam'].sum(), 1e-9)), 3), round(float(inside.mean()), 3)],
        attention_inside=[round(float(e['attention'][0][t].sum()), 3), round(float(t.mean()), 3)], shap=e['shap'],
        star_params=star_values(row))


def star_values(row):
    return dict(mission='Kepler', disposition=row.koi_disposition, **{b: (None if pd.isna(v := getattr(row, a, None)) else float(v)) for a, b in STAR_COLS.items()})


def live_curve(row):
    """Folds the files downloaded so far, for the screen only; the models get the curve of prepare()."""
    import transit_views as tv
    done, orbit = [], (row.koi_period, row.koi_time0bk)
    def fold(ts, fs):
        for t, f in list(zip(ts, fs))[len(done):]:
            done.append((t, tv.detrend(t, f.astype(float), *orbit, row.koi_duration / 24)))
        t, f = map(np.concatenate, zip(*done))
        return [round(float(v), 6) for v in tv.phase_fold(t, f, *orbit, bins=400)[1]]
    return fold


def analyse(koi):
    """Download the star if necessary, prepare it as in the thesis and score it."""
    def tell(text, share, stage=0, **found):            # share: how far the bar is, 0 to 1
        steps[koi] = {**steps.get(koi, {}), 'text': text, 'share': share, 'stage': stage, **found}
    tell('Waiting for another star to finish' if _lock.locked() else 'Starting', 0)
    try:
        with _lock:                                     # one star at a time
            return _analyse(koi, tell)
    finally:
        steps.pop(koi, None)


def _analyse(koi, tell):
    import build_dataset as bd
    tell("Reading NASA's table of signals", .02)
    t = table()
    if koi not in t.index:
        raise NotFound(f'{koi} is not in the KOI table of NASA.')
    d = t.loc[[koi]].reset_index(drop=True)
    if d[['koi_period', 'koi_time0bk', 'koi_duration']].isna().any(axis=None):
        raise NotFound(f'NASA lists no complete orbit for {koi}, so it cannot be analysed.')
    d = bd.add_star_properties(d, cache=f'{ROOT}/data/star_properties.csv'); unknown = d[['radius', 'teff']].isna().any(axis=None)
    row = next(d.fillna({'radius': 1.0, 'teff': 5780.0}).itertuples())                                  # unknown star: assume Sun-like
    fold = live_curve(row)
    def files(done, total, ts, fs):
        found = dict(files=[done, total])
        try:
            if ts:
                found['curve'] = fold(ts, fs)
        except Exception:
            pass                                        # only a preview: it must never stop the analysis
        if done < total:
            tell(f'Downloading the light curve: file {done + 1} of {total}', .05 + .65 * done / total, 1, **found)
        else:
            tell('Folding the light curve', .72, 2, **found)
    tell('Looking up the light curve', .05, 1, star_params=star_values(row))
    data = bd.prepare(row, QUARTERS, CACHE, files)
    tell('Folding the light curve', .8, 2, curve=[round(float(v), 6) for v in data[0]])
    out = payload(row, *data, tell=tell)
    if unknown:
        out['origin'] += ' NASA has no measured radius or temperature for it, so the models were given the values of the Sun.'
    return out


def write_tables(data, cv):
    """stars.csv and metrics.json, from the predictions behind the thesis."""
    import sys
    from sklearn.model_selection import StratifiedKFold
    sys.path.insert(0, f'{ROOT}/docs/thesis')
    import results_text as rt
    z = np.load(data); y = z['y']; fold = np.zeros(len(y), int)
    for k, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(y, y)):
        fold[te] = k
    r = rt.load_results(cv); assert np.array_equal(r['bi']['y'], y) and np.array_equal(rt.star_ids(cv, y), z['ids'])
    pd.DataFrame(dict(koi=z['ids'], planet=y, fold=fold, random_forest=r['rf']['P'][0].round(4), xgboost=r['xgb']['P'][0].round(4), xgboost_measured=r['xgbm']['P'][0].round(4),
                      cnn=r['cnn']['P'][0].round(4), bilstm=r['bi']['P'][0].round(4))).to_csv(f'{MODELS}/stars.csv', index=False)
    M = {}
    for n, k in zip(NAMES, ('rf', 'xgb', 'xgbm', 'cnn', 'bi', 'blend')):
        m, s = r[k]['m'], r[k]['sd']
        M[n] = {a: round(float(m[b]), 4) for a, b in (('accuracy', 'Accuracy'), ('precision', 'Precision'), ('recall', 'Recall'), ('f1', 'F1-score'), ('auc', 'AUC'), ('mcc', 'MCC'))}
        M[n].update(cv_f1_mean=M[n]['f1'], cv_f1_std=round(float(s['F1-score']), 4))
    json.dump(M, open(f'{MODELS}/metrics.json', 'w', encoding='utf8'), indent=1)


def choose(per_group=10, seed=0):
    """Example stars: 40 random ones, half planets (one happens to be a mistake), and 10 that the average got wrong."""
    s = known(); avg = (s.bilstm + s.xgboost_measured) / 2; wrong = (avg >= .5) != (s.planet == 1); rng = np.random.default_rng(seed)
    pick = lambda m, n: list(rng.choice(s.index[m], n, replace=False))
    return pick(s.planet == 1, 2 * per_group) + pick(s.planet == 0, 2 * per_group) + pick(wrong & (s.planet == 1), per_group // 2) + pick(wrong & (s.planet == 0), per_group // 2)


def write(d):
    os.makedirs(STARS, exist_ok=True); path = f"{STARS}/{d['id']}.json"
    json.dump(d, open(path + '.tmp', 'w', encoding='utf8'), separators=(',', ':'), allow_nan=False); os.replace(path + '.tmp', path)


def single_file():
    """The page with all example stars packed inside, so that it opens without a server."""
    stars = [json.load(open(p, encoding='utf8')) for p in sorted(glob.glob(f'{STARS}/*.json'))]
    data = base64.b64encode(gzip.compress(json.dumps(stars, separators=(',', ':')).encode(), 9, mtime=0)).decode()
    page, mark = open(PAGE, encoding='utf8').read(), '<!-- packed stars -->'; assert page.count(mark) == 1
    return page.replace(mark, f'<script type="text/plain" id="packedStars">{data}</script>')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--star', metavar='KOI'); ap.add_argument('--export', action='store_true'); ap.add_argument('--tables', action='store_true', help='rebuild stars.csv and metrics.json')
    ap.add_argument('--single-file', action='store_true')
    ap.add_argument('--data', default=f'{ROOT}/data/kepler_full.npz'); ap.add_argument('--cv', default=f'{ROOT}/results/cv_full'); a = ap.parse_args()
    if a.tables:
        write_tables(a.data, a.cv)
    if a.star:
        try:
            d = analyse(a.star.upper())
        except NotFound as e:
            raise SystemExit(str(e))
        print(f"{d['id']}: {'planet' if d['verdict']['pred'] == 'planet' else 'false positive'} (score {d['verdict']['prob']:.3f}), NASA: {d['star_params']['disposition']}")
        print('  ' + '\n  '.join(f"{n}: {q['prob']:.3f}" for n, q in d['model_preds'].items())); print('  ' + d['origin'])
    if a.export:
        for i, koi in enumerate(dict.fromkeys(choose()), 1):
            write(analyse(koi)); print(i, koi, flush=True)
    if a.single_file:
        open(SINGLE, 'w', encoding='utf8', newline='\n').write(single_file()); print(f'{SINGLE}: {os.path.getsize(SINGLE) / 1e6:.1f} MB')
