"""Automatic retraining that remembers earlier runs and only ever swaps in a model
that does at least as well.

    python src/auto_train.py                     # one improvement cycle
    python src/auto_train.py --grow 100          # ... adding 100 new stars per class
    python src/auto_train.py --status            # history of all cycles
    python src/auto_train.py --predict K00001.01 # score one star with the current model

What is remembered, all under auto/:
    stars.csv       every star used so far; each cycle adds new ones and re-reads
                    NASA's labels, so a candidate that gets confirmed joins in
    study.db        every hyper-parameter trial; the search continues, not restarts
    champion.pt     the model in use          versions/   every model that was accepted
    history.jsonl   one line per cycle: data, settings, scores, decision

How it avoids fooling itself: a star's group is fixed for ever by a hash of its ID.
    65% dev    training and tuning
    15% gate   decides whether the new model replaces the current one
    20% test   never influences anything; only reported
"""
import argparse, hashlib, json, os, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import build_dataset as bd
from transit_views import N_SCALARS
from oe_bilstm import OddEvenBiLSTM, augment_views, fit, predict

HOME, QUARTERS, CACHE = 'auto', 10, 'data/raw_q10'
DEFAULT = dict(hidden=32, dropout=0.3, lr=2e-3, weight_decay=1e-3, batch=32)


def bucket(kepid):
    return int(hashlib.md5(str(int(kepid)).encode()).hexdigest(), 16) % 100


def group(kepid):
    b = bucket(kepid)
    return 'test' if b < 20 else 'gate' if b < 35 else 'dev'


def choose_stars(table, known, grow):
    """Keep every known star that still has a firm label, add `grow` per class."""
    keep = table[table.kepoi_name.isin(known)]
    fresh = table[~table.kepid.isin(keep.kepid)].copy()
    fresh['order'] = [hashlib.md5(k.encode()).hexdigest() for k in fresh.kepoi_name]
    fresh = fresh.sort_values('order').drop_duplicates('kepid')
    new = [g.head(grow) for _, g in fresh.groupby('koi_disposition')]
    return pd.concat([keep] + new).drop(columns='order', errors='ignore'), sum(map(len, new))


def load_stars(stars):
    os.makedirs(CACHE, exist_ok=True)
    def one(row):
        try:
            _, views, scalars = bd.prepare(row, QUARTERS, CACHE)
            return row.kepoi_name, row.kepid, int(row.koi_disposition == 'CONFIRMED'), views, scalars
        except Exception as e:
            print(f'  SKIP {row.kepoi_name}: {type(e).__name__} {e}', flush=True)
    with ThreadPoolExecutor(16) as ex:
        rows = [r for r in ex.map(one, stars.itertuples()) if r]
    if len(rows) < 0.95 * len(stars):       # e.g. the network dropped: do not learn from, or remember, half a data set
        raise SystemExit(f'Only {len(rows)} of {len(stars)} stars available. Cycle stopped, nothing changed; run it again.')
    ids, kep, y, v, s = zip(*rows)
    return np.array(ids), np.array([group(k) for k in kep]), np.array(y), np.stack(v), np.stack(s)


def train_one(p, X, y, tr, val, seed, epochs=80):
    torch.manual_seed(seed)
    model = OddEvenBiLSTM(hidden=p['hidden'], dropout=p['dropout'], n_scalars=N_SCALARS)
    return fit(model, X, y, tr, val, augment=augment_views, seed=seed, epochs=epochs,
               lr=p['lr'], weight_decay=p['weight_decay'], batch=p['batch'])[0]


def ensemble(p, X, y, dev, seed, k, epochs=80):
    """k models, each stopped early on a different k-th of dev.
    Returns them with their out-of-fold AUC."""
    models, oof = [], np.zeros(len(dev))
    for i, (a, b) in enumerate(StratifiedKFold(k, shuffle=True, random_state=seed).split(dev, y[dev])):
        m = train_one(p, X, y, dev[a], dev[b], seed + i, epochs)
        models.append(m); oof[b] = predict(m, *[x[dev[b]] for x in X])
    return models, roc_auc_score(y[dev], oof)


def tune(X, y, dev, trials, epochs):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    store = f'sqlite:///{HOME}/study.db'
    # Scores from different amounts of data are not comparable, so each data size has
    # its own study, seeded with the best settings of all earlier ones.
    past = []
    for s in optuna.get_all_study_summaries(store):
        if s.best_trial is not None:
            past.append((s.datetime_start, s.best_trial.params))
    study = optuna.create_study(study_name=f'dev{len(dev)}', storage=store, direction='maximize', load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=len(dev) + len(past)))
    if not study.trials:
        study.enqueue_trial(DEFAULT)
        for _, p in sorted(past, key=lambda q: q[0])[-3:]:
            study.enqueue_trial(p, skip_if_exists=True)

    def objective(t):
        p = dict(hidden=t.suggest_categorical('hidden', [16, 32, 48, 64]),
                 dropout=t.suggest_float('dropout', 0.1, 0.6),
                 lr=t.suggest_float('lr', 5e-4, 6e-3, log=True),
                 weight_decay=t.suggest_float('weight_decay', 1e-4, 3e-2, log=True),
                 batch=t.suggest_categorical('batch', [16, 32, 64]))
        auc = ensemble(p, X, y, dev, 7, 3, epochs)[1]
        print(f'  trial {t.number}: dev AUC {auc:.4f}  {p}', flush=True)
        return auc
    study.optimize(objective, n_trials=trials)
    return study.best_params, len(study.trials)


def ens_predict(models, X):
    return np.mean([predict(m, *X) for m in models], axis=0)


def save(path, models, params, info):
    torch.save({'params': params, 'states': [m.state_dict() for m in models], 'info': info}, path)


def load(path):
    b = torch.load(path, weights_only=True)
    models = []
    for s in b['states']:
        m = OddEvenBiLSTM(hidden=b['params']['hidden'], dropout=b['params']['dropout'], n_scalars=N_SCALARS)
        m.load_state_dict(s); models.append(m.eval())
    return models, b


def history():
    p = f'{HOME}/history.jsonl'
    return [json.loads(l) for l in open(p, encoding='utf8')] if os.path.exists(p) else []


def cycle(a):
    t0 = time.time()
    os.makedirs(f'{HOME}/versions', exist_ok=True)
    run = len(history()) + 1
    print(f'=== cycle {run} ===')
    memory = f'{HOME}/stars.csv'
    if os.path.exists(memory):
        known = pd.read_csv(memory).kepoi_name
    elif os.path.exists('data/kepler_balanced.npz'):
        known = np.load('data/kepler_balanced.npz')['ids']
    else:
        known = []
    stars, added = choose_stars(bd.fetch_table(), known, a.grow)
    ids, grp, y, V, S = load_stars(stars)
    stars[stars.kepoi_name.isin(ids)][['kepoi_name', 'kepid', 'koi_disposition']].to_csv(memory, index=False)
    X = (V, S)
    dev, gate, test = (np.where(grp == g)[0] for g in ('dev', 'gate', 'test'))
    print(f'{len(y)} stars ({added} new): dev {len(dev)}, gate {len(gate)}, test {len(test)}')

    params, n_trials = tune(X, y, dev, a.trials, a.epochs)
    models, oof = ensemble(params, X, y, dev, 1000 * run, a.members, a.epochs)
    at = lambda ms, idx: float(roc_auc_score(y[idx], ens_predict(ms, [x[idx] for x in X])))
    new_gate, champ = at(models, gate), f'{HOME}/champion.pt'
    old_gate = at(load(champ)[0], gate) if os.path.exists(champ) else None
    accept = old_gate is None or new_gate >= old_gate
    info = dict(cycle=run, time=datetime.now().isoformat(timespec='seconds'), stars=len(y), added=added,
                planets=int(y.sum()), trials_remembered=n_trials, params=params, dev_auc=round(float(oof), 4),
                gate_auc=round(new_gate, 4), champion_gate_auc=None if old_gate is None else round(old_gate, 4),
                accepted=bool(accept))
    if accept:
        save(f'{HOME}/versions/v{run:03d}.pt', models, params, info)
        save(champ + '.tmp', models, params, info); os.replace(champ + '.tmp', champ)
    info['test_auc_in_use'] = round(at(load(champ)[0], test), 4)       # report only
    info['minutes'] = round((time.time() - t0) / 60, 1)
    with open(f'{HOME}/history.jsonl', 'a', encoding='utf8') as f:
        f.write(json.dumps(info) + '\n')
    print(f"gate AUC: new {new_gate:.4f}, current {'-' if old_gate is None else f'{old_gate:.4f}'}"
          f" -> {'ACCEPTED' if accept else 'kept the current model'}")
    print(f"test AUC of the model in use: {info['test_auc_in_use']:.4f}   ({info['minutes']} min)")


def status():
    for h in history():
        print(f"cycle {h['cycle']:>3}  {h['time']}  stars={h['stars']:<5} trials={h['trials_remembered']:<4} "
              f"gate={h['gate_auc']:.3f} (was {h['champion_gate_auc']})  "
              f"{'ACCEPTED' if h['accepted'] else 'rejected'}  test={h['test_auc_in_use']:.3f}")


def predict_star(koi):
    t = bd.fetch_table(firm_only=False)
    hit = t[t.kepoi_name == koi]
    if hit.empty:
        raise SystemExit(f'{koi} is not in the NASA table, or lacks a period, transit time or duration')
    row = next(hit.itertuples())
    os.makedirs(CACHE, exist_ok=True)
    _, v, s = bd.prepare(row, QUARTERS, CACHE)
    models, b = load(f'{HOME}/champion.pt')
    p = ens_predict(models, [v[None], s[None]])[0]
    seen = os.path.exists(f'{HOME}/stars.csv') and koi in set(pd.read_csv(f'{HOME}/stars.csv').kepoi_name) and group(row.kepid) == 'dev'
    print(f"{koi}: {'planet' if p >= 0.5 else 'false positive'} (score {p:.3f}), NASA: {row.koi_disposition}, "
          f"model v{b['info']['cycle']:03d}{'  [was in the training stars]' if seen else ''}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--grow', type=int, default=50, help='new stars per class per cycle')
    ap.add_argument('--trials', type=int, default=10, help='new tuning trials per cycle')
    ap.add_argument('--members', type=int, default=5); ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--status', action='store_true'); ap.add_argument('--predict', metavar='KOI')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    status() if a.status else predict_star(a.predict) if a.predict else cycle(a)
