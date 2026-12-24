"""Keep improving the four sub-models, one after another, and never forget a result.

    python src/improve.py --rounds 1      # one round: XGBoost, Random Forest, BiLSTM, CNN
    python src/improve.py --rounds 0      # rounds without end (stop: create the file auto/STOP)
    python src/improve.py --status        # what was tried and what is in use
    python src/improve.py --predict K00069.01

Each turn continues the stored search for better settings of one sub-model. If the search
finds better ones, the sub-model is trained again and replaces the current one only when a
bootstrap on the gate stars is at least 95% sure that it is better. The combined system
weighs the four sub-models by their predictions on development stars that they had not seen.

A star's group is fixed by its number (see auto_train.py): dev trains and tunes, gate
accepts, test is only reported.
"""
import argparse, contextlib, hashlib, json, os, time
from datetime import datetime
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from auto_train import group
import fusion_cnn, oe_bilstm as oe, tabular

HOME, DATA, FOLDS = 'auto/improve', 'data/kepler_full.npz', 3
TREES, ORDER = ('xgb', 'rf'), ('xgb', 'rf', 'bilstm', 'cnn')
START = dict(xgb=dict(n_estimators=700, max_depth=5, learning_rate=.03, subsample=.8, colsample_bytree=.4, min_child_weight=3, reg_lambda=2.),
             rf=dict(kind='extra', n_estimators=400, max_features=.3, min_samples_leaf=1),
             bilstm=dict(hidden=32, dropout=.3, lr=2e-3, weight_decay=1e-3, batch=32),
             cnn=dict(dropout=.4, lr=1e-3, weight_decay=1e-3, batch=64))


class Stop(Exception):
    pass


def check_stop():
    if os.path.exists('auto/STOP'):
        raise Stop


@contextlib.contextmanager
def only_one(path='auto/training.lock'):
    """Held by the operating system, so it disappears with the program that holds it."""
    import msvcrt
    os.makedirs(os.path.dirname(path), exist_ok=True)
    f = open(path, 'a+')
    try:
        f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        f.close(); raise SystemExit('Training is already running.')
    try:
        yield
    finally:
        f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1); f.close()


def suggest(name, t):
    f, c, i = t.suggest_float, t.suggest_categorical, t.suggest_int
    if name == 'xgb':
        return dict(n_estimators=i('n_estimators', 300, 1500, step=100), max_depth=i('max_depth', 3, 8), learning_rate=f('learning_rate', .01, .1, log=True),
                    subsample=f('subsample', .5, 1), colsample_bytree=f('colsample_bytree', .15, .9), min_child_weight=f('min_child_weight', .5, 12, log=True),
                    reg_lambda=f('reg_lambda', .3, 20, log=True))
    if name == 'rf':
        return dict(kind=c('kind', ['forest', 'extra']), n_estimators=i('n_estimators', 300, 900, step=100), max_features=f('max_features', .05, .7), min_samples_leaf=i('min_samples_leaf', 1, 6))
    if name == 'bilstm':
        return dict(hidden=c('hidden', [24, 32, 48, 64]), dropout=f('dropout', .1, .5), lr=f('lr', 7e-4, 6e-3, log=True), weight_decay=f('weight_decay', 1e-4, 3e-2, log=True), batch=c('batch', [32, 64, 128]))
    return dict(dropout=f('dropout', .2, .6), lr=f('lr', 3e-4, 4e-3, log=True), weight_decay=f('weight_decay', 1e-4, 3e-2, log=True), batch=c('batch', [32, 64, 128]))


def network(name, p):
    return oe.OddEvenBiLSTM(hidden=p['hidden'], dropout=p['dropout'], n_scalars=8) if name == 'bilstm' else fusion_cnn.FusionCNN(dropout=p['dropout'])


def train(name, p, X, y, idx, seed, threads):
    """One model from the rows idx; networks set 15% of them aside to stop in time."""
    if name in TREES:
        q = dict(p); kw = dict(random_state=seed, n_jobs=threads)
        if name == 'xgb':
            from xgboost import XGBClassifier
            m = XGBClassifier(**q, **kw)
        else:
            from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
            m = dict(forest=RandomForestClassifier, extra=ExtraTreesClassifier)[q.pop('kind')](class_weight='balanced', **q, **kw)
        return m.fit(X[0][idx], y[idx])
    import torch
    from sklearn.model_selection import train_test_split
    torch.set_num_threads(threads); torch.manual_seed(seed)
    tr, val = train_test_split(idx, test_size=.15, stratify=y[idx], random_state=seed)
    m, _ = oe.fit(network(name, p), X, y, tr, val, augment=oe.augment_views if name == 'bilstm' else fusion_cnn.augment, seed=seed,
                  epochs=80, patience=12, lr=p['lr'], batch=p['batch'], weight_decay=p['weight_decay'])
    return m


def score(name, m, X, idx=slice(None)):
    return m.predict_proba(X[0][idx])[:, 1] if name in TREES else oe.predict(m, *[x[idx] for x in X])


def cross_val(name, p, X, y, dev, threads, seed=7, give_up=None):
    """Models and out-of-fold predictions on dev. give_up(first-fold AUC) ends hopeless trials early."""
    models, oof = [], np.zeros(len(dev))
    for k, (a, b) in enumerate(StratifiedKFold(FOLDS, shuffle=True, random_state=7).split(dev, y[dev])):
        check_stop()
        models.append(train(name, p, X, y, dev[a], seed + k, threads)); oof[b] = score(name, models[-1], X, dev[b])
        if k == 0 and give_up:
            give_up(roc_auc_score(y[dev[b]], oof[b]))
    return models, oof


def surely_better(y, new, old, n=2000):
    """Share of bootstrap samples of the stars in which new has the higher AUC."""
    rng = np.random.default_rng(0); d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(y):
            d.append(roc_auc_score(y[i], new[i]) - roc_auc_score(y[i], old[i]))
    d = np.array(d)
    return float((d > 0).mean() + .5 * (d == 0).mean())


def mean_score(name, models, X, idx=slice(None)):
    return np.mean([score(name, m, X, idx) for m in models], 0)


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


class Data:
    def __init__(self, path=DATA):
        z = np.load(path); self.y, self.ids = z['y'], z['ids']
        self.key = hashlib.md5(('|'.join(self.ids) + str(self.y.tolist())).encode()).hexdigest()[:8]
        g = np.array([group(k) for k in z['kepid']]); self.dev, self.gate, self.test = (np.where(g == n)[0] for n in ('dev', 'gate', 'test'))
        self._z = z; self._x = {}

    def x(self, name):
        kind = 'trees' if name in TREES else name
        if kind not in self._x:
            z = self._z; f, v, s = z['flux'], z['views'], z['scalars']; cache = f'{HOME}/tabular_{self.key}.npy'
            if kind == 'trees':
                if not os.path.exists(cache):
                    np.save(cache, tabular.everything(f, v, s))
                self._x[kind] = (np.load(cache),)
            else:
                self._x[kind] = (v, s) if kind == 'bilstm' else fusion_cnn.inputs(f, v, s, z['durfrac'])
        return self._x[kind]


def in_use(name):
    p = f'{HOME}/{name}.joblib'
    return joblib.load(p) if os.path.exists(p) else None


def search(name, d, minutes, trials, threads):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING); store = f'sqlite:///{HOME}/study.db'
    study = optuna.create_study(study_name=f'{name}_{d.key}', storage=store, direction='maximize', load_if_exists=True, sampler=optuna.samplers.TPESampler(n_startup_trials=8))
    if not study.trials:
        study.enqueue_trial(START[name]); old = in_use(name)
        if old:
            study.enqueue_trial(old['params'], skip_if_exists=True)

    def objective(t):
        check_stop(); p = suggest(name, t); X = d.x(name)
        done = [q for q in study.get_trials(deepcopy=False) if q.state == optuna.trial.TrialState.COMPLETE]
        best = max(done, key=lambda q: q.value).user_attrs['first'] if done else 0

        def give_up(first):
            t.set_user_attr('first', first)
            if first < best - .004:
                raise optuna.TrialPruned
        auc = roc_auc_score(d.y[d.dev], cross_val(name, p, X, d.y, d.dev, threads, give_up=give_up)[1])
        print(f'  {name} trial {t.number}: dev AUC {auc:.4f}', flush=True); return auc
    study.optimize(objective, n_trials=trials, timeout=60 * minutes)
    return study.best_params, study.best_value, len(study.trials)


def combine(d):
    """The system: a logistic regression on the sub-models' unseen dev predictions."""
    c = {n: b for n in ORDER if (b := in_use(n)) and b['data'] == d.key}
    if not c:
        return {}
    L = lambda part: np.column_stack([logit(b[part]) for b in c.values()])
    m = LogisticRegression(C=1.).fit(L('oof'), d.y[d.dev]); joblib.dump(dict(names=list(c), model=m), f'{HOME}/system.joblib')
    p = {k: m.predict_proba(L(k))[:, 1] for k in ('gate_p', 'test_p')}; y = d.y[d.test]; q = p['test_p'] >= .5
    return dict(members=list(c), gate_auc=round(roc_auc_score(d.y[d.gate], p['gate_p']), 4), test_auc=round(roc_auc_score(y, p['test_p']), 4), test_accuracy=round(accuracy_score(y, q), 4),
                false_positives_caught=round(float((~q[y == 0]).mean()), 4), planets_kept=round(float(q[y == 1].mean()), 4))


def turn(name, d, minutes, trials, threads):
    t0 = time.time(); old = in_use(name)
    params, dev_auc, n = search(name, d, minutes, trials, threads)
    line = dict(time=datetime.now().isoformat(timespec='seconds'), model=name, data=d.key, stars=len(d.y), trials=n, dev_auc=round(dev_auc, 4))
    if old and old['data'] == d.key and old['params'] == params:
        line['decision'] = 'no better settings found'
    else:
        X = d.x(name); models, oof = cross_val(name, params, X, d.y, d.dev, threads, seed=1000 + n)
        new = dict(params=params, data=d.key, models=models, oof=oof, gate_p=mean_score(name, models, X, d.gate), test_p=mean_score(name, models, X, d.test))
        y = d.y[d.gate]; line['gate_auc'] = round(roc_auc_score(y, new['gate_p']), 4); ok = True
        if old:
            was = mean_score(name, old['models'], X, d.gate); line['gate_auc_before'] = round(roc_auc_score(y, was), 4)
            line['surely_better'] = round(surely_better(y, new['gate_p'], was), 3)
            ok = line['surely_better'] >= (.95 if old['data'] == d.key else .5)       # new data: enough not to be worse
        line['decision'] = 'accepted' if ok else 'kept the current model'
        if ok:
            tmp = f'{HOME}/{name}.tmp'; joblib.dump(new, tmp, compress=3); os.replace(tmp, f'{HOME}/{name}.joblib')
    now = in_use(name)
    if now['data'] == d.key:
        line['test_auc_in_use'] = round(roc_auc_score(d.y[d.test], now['test_p']), 4)       # report only
    line['system'] = combine(d); line['minutes'] = round((time.time() - t0) / 60, 1)
    with open(f'{HOME}/history.jsonl', 'a', encoding='utf8') as f:
        f.write(json.dumps(line) + '\n')
    print(json.dumps(line), flush=True)


def rounds(count, minutes=60, trials=25, threads=6, rest=5, models=ORDER, before_round=lambda: None):
    os.makedirs(HOME, exist_ok=True); n = 0
    while not count or n < count:
        before_round(); d = Data()
        for name in models:
            check_stop(); turn(name, d, minutes, trials, threads)
        n += 1
        for _ in range(int(rest * 6) if not count or n < count else 0):      # let the computer cool down
            check_stop(); time.sleep(10)


def status():
    for l in open(f'{HOME}/history.jsonl', encoding='utf8'):
        h = json.loads(l); s = h['system']
        print(f"{h['time']}  {h['model']:<7} trials={h['trials']:<4} dev={h['dev_auc']:.4f}  test={h.get('test_auc_in_use', '-')}  {h['decision']:<26} system test AUC={s.get('test_auc')} accuracy={s.get('test_accuracy')}")


def predict_star(koi):
    import build_dataset as bd
    t = bd.fetch_table(firm_only=False); hit = t[t.kepoi_name == koi]
    if hit.empty:
        raise SystemExit(f'{koi} is not in the NASA table')
    r = next(hit.itertuples()); os.makedirs('data/raw_q10', exist_ok=True); f, v, s = (x[None] for x in bd.prepare(r, 10, 'data/raw_q10'))
    X = dict(bilstm=(v, s), cnn=fusion_cnn.inputs(f, v, s, [r.koi_duration / 24 / r.koi_period])); X['xgb'] = X['rf'] = (tabular.everything(f, v, s),)
    b = joblib.load(f'{HOME}/system.joblib'); p = {n: float(mean_score(n, in_use(n)['models'], X[n])[0]) for n in b['names']}
    total = b['model'].predict_proba([[logit(q) for q in p.values()]])[0, 1]
    print(f"{koi}: {'planet' if total >= .5 else 'false positive'} (score {total:.3f}), NASA: {r.koi_disposition}\n  " + '  '.join(f'{n} {q:.3f}' for n, q in p.items()))
    if group(r.kepid) == 'dev' and koi in np.load(DATA)['ids']:
        print('  This star was used in training, so the answer is not a test.')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--rounds', type=int, default=1); ap.add_argument('--minutes', type=float, default=60, help='search time per sub-model and round')
    ap.add_argument('--trials', type=int, default=25); ap.add_argument('--threads', type=int, default=6); ap.add_argument('--models', nargs='+', choices=ORDER, default=ORDER)
    ap.add_argument('--data', default=DATA); ap.add_argument('--home', default=HOME)
    ap.add_argument('--status', action='store_true'); ap.add_argument('--predict', metavar='KOI'); a = ap.parse_args(); HOME, DATA = a.home, a.data
    Data.__init__.__defaults__ = (DATA,)
    if a.status or a.predict:
        status() if a.status else predict_star(a.predict)
    else:
        with only_one(f'{HOME}/training.lock' if HOME != 'auto/improve' else 'auto/training.lock'):
            try:
                rounds(a.rounds, a.minutes, a.trials, a.threads, models=a.models)
            except Stop:
                print('Stopped by auto/STOP.')
