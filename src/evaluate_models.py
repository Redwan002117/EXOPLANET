"""Compare models on data/kepler_balanced.npz with repeated 5-fold cross-validation.

Every model gets the same folds. In each fold 20% is a locked test part; 15% of
the rest picks the stopping epoch. Each star is scored only by models that never
saw it. One host star = one row, so there is no leakage between folds.

    python src/evaluate_models.py --model oe_bilstm      # writes results/cv/oe_bilstm.npz
    python src/evaluate_models.py --report               # table + paired bootstrap
"""
import argparse, glob, os, time
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             matthews_corrcoef, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split

OUT = 'results/cv'
# which columns of `scalars` each variant gets
COLUMNS = {'plus': [0, 1, 2], 'centroid': [0, 1, 2, 3, 4], 'star': [0, 1, 2, 5, 6, 7], 'full': list(range(8))}
LABELS = {
    'oe_full': 'Odd-Even BiLSTM + signal, centroid and star properties',
    'xgb_full': 'XGBoost, repaired features + signal, centroid and star properties',
    'blend_full': 'Average of BiLSTM and XGBoost, both with everything',
    'full_no_oe': 'BiLSTM with everything except the odd/even comparison',
    'rf_full': 'Random Forest, repaired features + signal, centroid and star properties',
    'xgb_all': 'XGBoost, features, all measured values and the 4 views', 'rf_all': 'Extra Trees, features, all measured values and the 4 views',
    'cnn_full': 'Dual-view CNN + the 4 views and all measured values',
    'oe_star': 'Odd-Even BiLSTM + signal and star properties',
    'xgb_star': 'XGBoost, repaired features + signal and star properties',
    'xgb_plus': 'XGBoost, repaired features + depth, period, duration',
    'oe_centroid': 'Odd-Even BiLSTM + depth, period, duration + centroid shift',
    'xgb_centroid': 'XGBoost, repaired features + period, duration + centroid shift',
    'oe_plus': 'Odd-Even BiLSTM + depth, period, duration',
    'oe_bilstm': 'Odd-Even BiLSTM, views only', 'no_secondary': '  without secondary view',
    'no_odd_even': '  without odd/even comparison', 'primary_only': '  primary view only (plain BiLSTM)',
    'oe_cnn': 'Control: CNN encoder, same 4 views', 'xgb_views': 'Control: XGBoost on the 4 views',
    'nb_cnn': 'Notebook DualViewCNN', 'nb_bilstm': 'Old notebook BiLSTM (2000 points)',
    'xgb_fixed': 'XGBoost, 30 features with repaired odd/even + secondary',
    'xgb': 'Notebook XGBoost, 30 features',
    'blend_centroid': 'Average of BiLSTM and XGBoost, both with centroid shift',
    'blend': 'Average of proposed BiLSTM and repaired XGBoost', 'rf_fixed': 'Random Forest, 30 features with repaired odd/even + secondary',
    'rf': 'Notebook Random Forest, 30 features'}


def cnn_scale(v):
    v = v - np.median(v)
    return (v / max(abs(v.min()), 1e-6)).astype(np.float32)


def run(name, path, repeats, threads, folds, save=None):
    """save: folder that receives the trained models of the first repeat (XGBoost and the networks)."""
    import torch
    import oe_bilstm as oe
    torch.set_num_threads(threads)
    z = np.load(path); y, views, flux = z['y'], z['views'], z['flux']
    aug, kw, last = None, {}, {}
    kind, _, variant = name.partition('_')
    cols = COLUMNS['full'] if name == 'full_no_oe' else COLUMNS.get(variant)
    if kind in ('xgb', 'rf'):
        if name == 'xgb_views':
            F = views.reshape(len(y), -1)
        elif variant == 'all':
            from tabular import everything
            F = everything(flux, views, z['scalars'])
        else:
            from pipeline import extract_features
            feats = [extract_features(f) for f in flux]
            if variant == 'fixed' or cols:
                for d, v in zip(feats, views):
                    _, odd, even, sec = np.median(v[:, 46:55], axis=1)
                    d.update(even_odd_diff=abs(odd - even), secondary_ratio=-sec,
                             secondary_depth=-sec * d['transit_depth'])
            F = np.array([list(d.values()) for d in feats])
            if cols:
                F = np.hstack([F, z['scalars'][:, cols]])
        from sklearn.ensemble import RandomForestClassifier
        from xgboost import XGBClassifier
        def fold(tr, val, te, seed):
            idx = np.r_[tr, val]
            if variant == 'all':                             # settings chosen on the dev stars of auto_train.py
                from improve import START, train
                return train(kind, START[kind], (F,), y, idx, seed, threads).predict_proba(F[te])[:, 1]
            m = (RandomForestClassifier(400, class_weight='balanced', random_state=seed, n_jobs=threads) if kind == 'rf'
                 else XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.02, subsample=0.8,
                                    colsample_bytree=0.7, min_child_weight=3, reg_lambda=2.0,
                                    random_state=seed, n_jobs=threads))
            last['m'] = m.fit(F[idx], y[idx])
            return m.predict_proba(F[te])[:, 1]
    else:
        if name == 'nb_cnn':
            from pipeline import DualViewCNN, extract_local_view
            loc = np.stack([cnn_scale(extract_local_view(f, width=float(np.clip(4 * d, .01, 1))))
                            for f, d in zip(flux, z['durfrac'])])
            X = (np.stack([cnn_scale(f) for f in flux])[:, None], loc[:, None])
            make, kw = DualViewCNN, dict(lr=5e-4, batch=16)
            aug = lambda *xs: [x + torch.randn_like(x) * 0.03 for x in xs]
        elif name == 'cnn_full':
            import fusion_cnn
            X = fusion_cnn.inputs(flux, views, z['scalars'], z['durfrac'])
            make, kw, aug = fusion_cnn.FusionCNN, dict(lr=1e-3, batch=64, patience=12), fusion_cnn.augment
        elif name == 'nb_bilstm':
            from pipeline import BiLSTMNet
            X = (np.stack([cnn_scale(f) for f in flux]),)
            make, kw = BiLSTMNet, dict(lr=5e-4, batch=16, epochs=25, patience=8)
            aug = lambda *xs: [x + torch.randn_like(x) * 0.03 for x in xs]
        else:
            X, aug = (views,), oe.augment_views
            if cols:
                X = (views, z['scalars'][:, cols])
            opts = dict(n_scalars=len(cols), use_odd_even=name != 'full_no_oe') if cols else {'oe_bilstm': {}, 'no_secondary': dict(use_secondary=False),
                    'no_odd_even': dict(use_odd_even=False),
                    'primary_only': dict(use_secondary=False, use_odd_even=False),
                    'oe_cnn': dict(encoder=oe.ConvEncoder)}[name]
            make = lambda: oe.OddEvenBiLSTM(**opts)
        def fold(tr, val, te, seed):
            torch.manual_seed(seed)
            m, _ = oe.fit(make(), X, y, tr, val, augment=aug, seed=seed, **kw)
            last['m'] = m
            return oe.predict(m, *[x[te] for x in X])
    P, t0 = np.full((repeats, len(y)), np.nan), time.time()
    for r in range(repeats):
        for k, (dev, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=r).split(views, y)):
            if k not in folds:
                continue
            tr, val = train_test_split(dev, test_size=0.15, stratify=y[dev], random_state=r)
            P[r, te] = fold(tr, val, te, 100 * r + k)
            if save and r == 0:
                os.makedirs(save, exist_ok=True)
                last['m'].save_model(f'{save}/{name}_{k}.ubj') if kind == 'xgb' else torch.save(last['m'].state_dict(), f'{save}/{name}_{k}.pt')
            print(f'{name} repeat {r} fold {k} auc={roc_auc_score(y[te], P[r, te]):.3f} {time.time()-t0:.0f}s', flush=True)
    os.makedirs(OUT, exist_ok=True)
    tag = '' if len(folds) == 5 else '__' + '_'.join(map(str, folds))
    np.savez(f'{OUT}/{name}{tag}.npz', p=P, y=y, ids=z['ids'])


def scores(y, p):
    q = p >= 0.5
    return [roc_auc_score(y, p), accuracy_score(y, q), balanced_accuracy_score(y, q), f1_score(y, q), matthews_corrcoef(y, q)]


def load():
    res = {}
    for n in LABELS:
        parts = [np.load(f) for f in glob.glob(f'{OUT}/{n}.npz') + glob.glob(f'{OUT}/{n}__*.npz')]
        if parts:
            res[n] = (parts[0]['y'], np.nanmean(np.stack([q['p'] for q in parts]), axis=0))
            assert not np.isnan(res[n][1]).any(), f'{n}: incomplete folds'
    return res


def report():
    res = load(); lines = []
    y = next(iter(res.values()))[0]
    if 'oe_plus' in res and 'xgb_fixed' in res:              # plain average, nothing fitted
        n = min(len(res['oe_plus'][1]), len(res['xgb_fixed'][1]))
        res['blend'] = (y, (res['oe_plus'][1][:n] + res['xgb_fixed'][1][:n]) / 2)
    for v in ('centroid', 'full'):
        if f'oe_{v}' in res and f'xgb_{v}' in res:
            res[f'blend_{v}'] = (y, (res[f'oe_{v}'][1] + res[f'xgb_{v}'][1]) / 2)
    lines += [f'Out-of-fold results on {len(y)} real Kepler stars ({y.sum()} planets, {(y == 0).sum()} false positives).',
              'Mean +/- standard deviation over repeats; threshold fixed at 0.5.', '',
              '| Model | AUC | Accuracy | Bal. acc. | F1 | MCC |', '|---|---|---|---|---|---|']
    for n, (_, P) in res.items():
        s = np.array([scores(y, p) for p in P])
        lines.append(f'| {LABELS[n].strip()} | ' + ' | '.join(f'{m:.3f} ± {d:.3f}' for m, d in zip(s.mean(0), s.std(0))) + ' |')
    ref = next((n for n in ('oe_full', 'oe_star', 'oe_plus') if n in res), 'oe_bilstm')
    if ref in res:
        rng, a = np.random.default_rng(0), res[ref][1].mean(0)
        lines += ['', f'AUC advantage of "{LABELS[ref]}" (repeats averaged per star, 2000 paired bootstraps over stars):', '',
                  '| Compared with | Difference | 95% interval |', '|---|---|---|']
        idx = [i for i in (rng.integers(0, len(y), len(y)) for _ in range(2000)) if 0 < y[i].sum() < len(y)]
        for n, (_, P) in res.items():
            if n != ref:
                b = P.mean(0)
                d = [roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]) for i in idx]
                lo, hi = np.percentile(d, [2.5, 97.5])
                lines.append(f'| {LABELS[n].strip()} | {roc_auc_score(y, a) - roc_auc_score(y, b):+.3f} | {lo:+.3f} to {hi:+.3f} |')
    text = '\n'.join(lines)
    open(f'{OUT}/report.md', 'w', encoding='utf8').write(text + '\n')
    print(text)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=LABELS); ap.add_argument('--report', action='store_true')
    ap.add_argument('--data', default='data/kepler_balanced.npz'); ap.add_argument('--out', default=OUT)
    ap.add_argument('--repeats', type=int, default=3); ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--save-models', metavar='FOLDER', help='keep the models of the first repeat')
    a = ap.parse_args()
    OUT = a.out
    if a.report:
        report()
    else:
        run(a.model, a.data, a.repeats, a.threads, a.folds, a.save_models)
