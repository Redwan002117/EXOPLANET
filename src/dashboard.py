"""Give the web page real curves, real predictions and their explanations.

    python src/dashboard.py --star K00069.01      # analyse one star and print the scores
    python src/dashboard.py --models              # take over the models of the improvement rounds
    python src/dashboard.py --export              # write the example files in results/stars/
    python src/dashboard.py --single-file         # one HTML file with the example stars inside

The verdict comes from the combined system of src/improve.py: XGBoost, Random Forest, BiLSTM
and CNN, joined by a logistic regression. saved_models/improved holds a fixed copy, so the page
does not change while the training goes on. Of each model there are three versions. A star that
helped to train them is scored by the one version that never saw it, any other star by the
average of all three. The best system of the thesis (saved_models/final) is shown for comparison.
"""
import argparse, base64, glob, gzip, json, os, shutil, threading
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMPROVED, MODELS, STARS = f'{ROOT}/saved_models/improved', f'{ROOT}/saved_models/final', f'{ROOT}/results/stars'
PAGE, SINGLE = f'{ROOT}/prototype/exoplanet_prototype.html', f'{ROOT}/prototype/exoplanet_dashboard_single_file.html'
QUARTERS, CACHE, FOLDS = 10, f'{ROOT}/data/raw_q10', 3
ALL, XGB, RF, BI, CNN, THESIS = NAMES = ('Combined system', 'XGBoost', 'Random Forest', 'BiLSTM', 'DualView CNN', 'Best system of the thesis')
KEYS = {'xgb': XGB, 'rf': RF, 'bilstm': BI, 'cnn': CNN}              # names in src/improve.py
MEASURED = ['signal: depth', 'signal: period', 'signal: duration', 'centre of light: significance', 'centre of light: distance',
            'star: radius', 'star: temperature', 'size of the object']
VIEWS = ['view: all transits', 'view: odd transits', 'view: even transits', 'view: half an orbit later']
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


class Forest:
    """The trees of scikit-learn as plain numbers. Same answers, but independent of its version."""
    def __init__(self, z, k):
        self.root, self.feature, self.limit, self.left, self.right, self.share = (z[f'{n}_{k}'] for n in ('root', 'feature', 'limit', 'left', 'right', 'share'))

    def predict(self, x):
        x = x.astype(np.float32); at = self.root.astype(np.int64)
        while (inner := self.left[at] >= 0).any():
            to = np.where(x[self.feature[at]] <= self.limit[at], self.left[at], self.right[at]); at = np.where(inner, to, at)
        return float(self.share[at].mean())

    @staticmethod
    def numbers(forest, k):
        trees = [e.tree_ for e in forest.estimators_]; root = np.cumsum([0] + [t.node_count for t in trees])[:-1]
        side = lambda n: np.concatenate([np.where(getattr(t, n) < 0, -1, getattr(t, n) + r) for t, r in zip(trees, root)]).astype(np.int32)
        v = np.concatenate([t.value[:, 0] for t in trees])
        return {f'root_{k}': root, f'feature_{k}': np.concatenate([np.maximum(t.feature, 0) for t in trees]).astype(np.int16), f'limit_{k}': np.concatenate([t.threshold for t in trees]),
                f'left_{k}': side('children_left'), f'right_{k}': side('children_right'), f'share_{k}': v[:, 1] / v.sum(1)}


def system():
    """Weights of the combined system and the sizes of its networks."""
    return once('system', lambda: json.load(open(f'{IMPROVED}/system.json', encoding='utf8')))


def combined(p):
    """The answer of the combined system from the scores of its four models."""
    q = {n: np.clip(p[KEYS[n]], 1e-4, 1 - 1e-4) for n in system()['names']}
    return 1 / (1 + np.exp(-system()['intercept'] - sum(w * np.log(q[n] / (1 - q[n])) for n, w in zip(system()['names'], system()['weights']))))


def model(name, k):
    def booster(path):
        from xgboost import Booster
        return Booster(model_file=path)
    def network(net, path):
        import torch
        net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)); return net.eval()
    def load():
        import fusion_cnn, oe_bilstm as oe
        if name == RF:
            with np.load(f'{IMPROVED}/rf.npz') as z:
                return Forest(z, k)
        return {XGB: lambda: booster(f'{IMPROVED}/xgb_{k}.ubj'), CNN: lambda: network(fusion_cnn.FusionCNN(n_scalars=system()['inputs']), f'{IMPROVED}/cnn_{k}.pt'),
                BI: lambda: network(oe.OddEvenBiLSTM(hidden=system()['hidden'], n_scalars=system()['inputs']), f'{IMPROVED}/bilstm_{k}.pt'),
                'thesis XGBoost': lambda: booster(f'{MODELS}/xgb_full_{k}.ubj'), 'thesis BiLSTM': lambda: network(oe.OddEvenBiLSTM(n_scalars=8), f'{MODELS}/oe_full_{k}.pt')}[name]()
    return once((name, k), load)


def known():
    """The stars used so far: their group (dev, gate, test), the version of the new models that never
    saw a dev star, the version of the thesis models that never saw it, and the saved scores."""
    return once('stars', lambda: pd.read_csv(f'{IMPROVED}/stars.csv').set_index('koi'))


def metrics():
    return once('metrics', lambda: json.load(open(f'{IMPROVED}/metrics.json', encoding='utf8')))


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


def explain(flux, views, scalars, checks, durfrac, folds, thesis_folds, tell=lambda *a, **k: None):
    """Scores and explanations of one star, averaged over the given versions of the models."""
    tell('Running XGBoost and Random Forest', .82, 3)
    import torch
    import fusion_cnn, oe_bilstm as oe, tabular, vetting
    from pipeline import extract_features
    from xgboost import DMatrix
    s = np.concatenate([scalars, checks])[None].astype(np.float32); F, V = flux[None], views[None].astype(np.float32); T = tabular.everything(F, V, s); p, mean = {}, lambda v: float(np.mean(v))
    p[XGB] = mean([model(XGB, k).predict(DMatrix(T))[0] for k in folds]); p[RF] = mean([model(RF, k).predict(T[0]) for k in folds])
    shap = np.mean([model(XGB, k).predict(DMatrix(T), pred_contribs=True)[0, :-1] for k in folds], 0)      # exact values, computed by XGBoost itself
    names = list(extract_features(flux)) + MEASURED + ['check: ' + n for n in vetting.NAMES]; n = len(names)
    shap = np.concatenate([shap[:n], shap[n:].reshape(4, 20).sum(1)]); names += VIEWS                       # the 20 steps of a view count as one fact
    tell('Running the CNN', .88, 4, scores=dict(p))
    C = fusion_cnn.inputs(F, V, s, [durfrac])
    p[CNN] = mean([oe.predict(model(CNN, k), *C)[0] for k in folds]); cam = np.mean([gradcam(model(CNN, k), C) for k in folds], 0)
    tell('Running the BiLSTM', .94, 5, scores=dict(p))
    p[BI] = mean([oe.predict(model(BI, k), V, s)[0] for k in folds])
    att = np.mean([model(BI, k).attention(torch.as_tensor(V))[0].numpy() for k in folds], 0)
    p[ALL] = float(combined(p)); X = DMatrix(np.hstack([tabular.features(F, V), scalars[None]])); B = V, scalars[None].astype(np.float32)
    p[THESIS] = mean([(model('thesis XGBoost', k).predict(X)[0] + oe.predict(model('thesis BiLSTM', k), *B)[0]) / 2 for k in thesis_folds])
    top = np.argsort(-np.abs(shap))[:8]
    return p, dict(local=C[1][0, 0], width=float(np.clip(4 * durfrac, .01, 1)), gradcam=cam, attention=att, shap=[dict(feature=names[i], val=round(float(shap[i]), 4), pos=bool(shap[i] > 0)) for i in top])


def versions(row):
    """Which versions of the models may score this signal, and why. A star counts as known also when
    the models learned from another of its signals."""
    s = known(); hit = s[s.kepid == row.kepid]
    if hit.empty:
        return range(FOLDS), range(5), 'This star was not used to build the models. The scores are the average of three versions of each model.'
    m = hit.iloc[0]; other = '' if hit.index[0] == row.kepoi_name else f' (through its signal {hit.index[0]})'
    if m.group == 'dev':
        return [int(m.fold)], [int(m.thesis_fold)], f'This star helped to train the models{other}. It was scored by the versions that never saw it in training.'
    text = f'This is one of the {int((s.group == "test").sum())} test stars{other}' if m.group == 'test' else f'This star was used only to choose between models{other}'
    return range(FOLDS), [int(m.thesis_fold)], text + '. No model saw it in training.'


def payload(row, flux, views, scalars, checks, **kw):
    """Everything the page shows about one star."""
    koi, durfrac = row.kepoi_name, row.koi_duration / 24 / row.koi_period; folds, thesis_folds, origin = versions(row)
    p, e = explain(flux, views, scalars, checks, durfrac, folds, thesis_folds, **kw)
    x = .5 + np.linspace(-.5, .5, 200) * e['width']; inside = np.abs(x - .5) < durfrac / 2; t = np.abs(np.linspace(-2.5, 2.5, 101)) < .5
    r = lambda a, n=4: [round(float(v), n) for v in a]
    if koi not in known().index:
        why = [w for bad, w in ((not .5 <= row.koi_period <= 100, 'its period is outside 0.5 to 100 days'), (not row.koi_model_snr >= 10, 'its signal is weaker than those used in training'),
                                (durfrac >= .2, 'its transit lasts more than 20% of the orbit')) if bad]
        if why:
            origin += ' Treat them with care: ' + ' and '.join(why) + ', so the models were never tested on such a star.'
    M = metrics()
    return dict(
        id=koi, mission='Kepler', final=True, origin=origin,
        label={'CONFIRMED': 'planet', 'FALSE POSITIVE': 'false_positive'}.get(row.koi_disposition, 'unknown'), nPoints=len(flux),
        verdict=dict(model=ALL, prob=round(p[ALL], 4), pred='planet' if p[ALL] >= .5 else 'false'),
        model_preds={n: dict(prob=round(p[n], 4), pred='planet' if p[n] >= .5 else 'false') for n in NAMES},
        models={n: M[n] for n in NAMES}, cnn=M[CNN], bilstm=M[BI], cnnConf=round(p[CNN], 4), bilstmConf=round(p[BI], 4), xgbConf=round(p[XGB], 4),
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
    import build_dataset as bd, vetting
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
    orbits = t.dropna(subset=['koi_period', 'koi_time0bk', 'koi_duration'])
    out = payload(row, *data, vetting.checks(row, 10 ** (data[2][0] - 3), CACHE, orbits), tell=tell)
    if unknown:
        out['origin'] += ' NASA has no measured radius or temperature for it, so the models were given the values of the Sun.'
    return out


def thesis_stars(data, cv):
    """saved_models/final/stars.csv, from the predictions behind the thesis."""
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


def scores(y, p, n=2000):
    """Scores of one model on the test stars; the margin of F1 comes from drawing the stars again."""
    from sklearn.metrics import f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score
    q = p >= .5; rng = np.random.default_rng(0); i = rng.integers(0, len(y), (n, len(y))); a, b = y[i] == 1, q[i]; f = 2 * (a & b).sum(1) / (a.sum(1) + b.sum(1))
    d = dict(accuracy=(q == y).mean(), precision=precision_score(y, q), recall=recall_score(y, q), f1=f1_score(y, q), auc=roc_auc_score(y, p), mcc=matthews_corrcoef(y, q), cv_f1_mean=f1_score(y, q), cv_f1_std=f.std())
    return {k: round(float(v), 4) for k, v in d.items()}


def take_models(home, data):
    """Copy the models in use of src/improve.py to saved_models/improved, with their scores."""
    import joblib, torch
    from sklearn.model_selection import StratifiedKFold
    import improve as im
    im.HOME, im.DATA = home, data; d = im.Data(data); b = {n: im.in_use(n) for n in im.ORDER}; s = joblib.load(f'{home}/system.joblib'); y, dev = d.y, d.dev
    assert list(s['names']) == list(b) and all(m['data'] == d.key and np.array_equal(m['ids'], d.ids[dev]) for m in b.values()), 'some models are older than the data: wait for the end of the round'
    new = IMPROVED + '.new'; shutil.rmtree(new, ignore_errors=True); os.makedirs(new); fold = np.full(len(y), -1)
    for k, (_, i) in enumerate(StratifiedKFold(FOLDS, shuffle=True, random_state=7).split(dev, y[dev])):
        fold[dev[i]] = k; b['xgb']['models'][k].get_booster().save_model(f'{new}/xgb_{k}.ubj')
        for n in ('bilstm', 'cnn'):
            torch.save(b[n]['models'][k].state_dict(), f'{new}/{n}_{k}.pt')
    np.savez_compressed(f'{new}/rf.npz', **{a: v for k, m in enumerate(b['rf']['models']) for a, v in Forest.numbers(m, k).items()})
    json.dump(dict(names=s['names'], weights=s['model'].coef_[0].tolist(), intercept=float(s['model'].intercept_[0]), inputs=d.n, hidden=b['bilstm']['params']['hidden'],
                   settings={n: m['params'] for n, m in b.items()}), open(f'{new}/system.json', 'w', encoding='utf8'), indent=1)
    p = {}
    for n, m in b.items():                              # dev stars: the prediction of the version that never saw them
        p[n] = im.mean_score(n, m['models'], d.x(n)); p[n][dev] = m['oof']
    p['combined'] = s['model'].predict_proba(np.column_stack([im.logit(p[n]) for n in b]))[:, 1]
    old = pd.read_csv(f'{MODELS}/stars.csv').set_index('koi').loc[d.ids]; p['thesis'] = ((old.bilstm + old.xgboost_measured) / 2).values
    group = np.full(len(y), 'gate'); group[dev] = 'dev'; group[d.test] = 'test'
    pd.DataFrame(dict(koi=d.ids, kepid=d._z['kepid'], planet=y, group=group, fold=fold, thesis_fold=old.fold.values, **{n: v.round(4) for n, v in p.items()})).to_csv(f'{new}/stars.csv', index=False)
    M = {name: scores(y[d.test], p[n][d.test]) for name, n in zip(NAMES, ('combined', 'xgb', 'rf', 'bilstm', 'cnn', 'thesis'))}
    json.dump(M, open(f'{new}/metrics.json', 'w', encoding='utf8'), indent=1)
    shutil.rmtree(IMPROVED, ignore_errors=True); os.replace(new, IMPROVED); _kept.clear()
    for n, m in M.items():
        print(f"{n:<26} accuracy {m['accuracy']:.4f}  AUC {m['auc']:.4f}")


def choose(per_group=10, seed=0):
    """Example stars: 40 random ones, half planets, and 10 that the best system of the thesis got wrong."""
    s = pd.read_csv(f'{MODELS}/stars.csv').set_index('koi'); avg = (s.bilstm + s.xgboost_measured) / 2; wrong = (avg >= .5) != (s.planet == 1); rng = np.random.default_rng(seed)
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
    ap.add_argument('--star', metavar='KOI'); ap.add_argument('--export', action='store_true'); ap.add_argument('--tables', action='store_true', help='rebuild the star list of the thesis models'); ap.add_argument('--models', action='store_true', help='copy the models of the improvement rounds')
    ap.add_argument('--single-file', action='store_true')
    ap.add_argument('--home', default=f'{ROOT}/auto/improve'); ap.add_argument('--data', default=f'{ROOT}/data/kepler_full.npz'); ap.add_argument('--cv', default=f'{ROOT}/results/cv_full'); a = ap.parse_args()
    if a.tables:
        thesis_stars(a.data, a.cv)
    if a.models:
        take_models(a.home, a.data)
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
