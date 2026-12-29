"""Keep improving the four sub-models, one after another, and never forget a result.

    python src/improve.py --rounds 1      # one round: XGBoost, Random Forest, BiLSTM, CNN
    python src/improve.py --rounds 0      # rounds without end (stop: create the file auto/STOP)
    python src/improve.py --status        # what was tried and what is in use
    python src/improve.py --predict K00069.01

Each turn continues the stored search for better settings of one sub-model. If the search
finds better ones, the sub-model is trained again and replaces the current one only when a
bootstrap on the gate stars is at least 95% sure that it is better. Rejected settings are not
tried again. All sub-models read the same: views, measured values and the checks of vetting.py. The combined system
weighs the four sub-models by their predictions on development stars that they had not seen.

A star's group is fixed by its number (see auto_train.py): dev trains and tunes, gate
accepts, test is only reported.
"""
import argparse, contextlib, hashlib, json, os, subprocess, sys, time, traceback
from datetime import datetime
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from auto_train import group
import fusion_cnn, oe_bilstm as oe, tabular, vetting

HOME, DATA, FOLDS = 'auto/improve', 'data/kepler_full.npz', 3
TREES, ORDER = ('xgb', 'rf'), ('xgb', 'rf', 'bilstm', 'cnn')
OLD = 8                                                 # measured values of models from before the checks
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


def network(name, p, n):
    return oe.OddEvenBiLSTM(hidden=p['hidden'], dropout=p['dropout'], n_scalars=n) if name == 'bilstm' else fusion_cnn.FusionCNN(n_scalars=n, dropout=p['dropout'])


def inputs(name, f, v, s, durfrac):
    """What a sub-model reads; s holds the measured values and the checks."""
    return (tabular.everything(f, v, s),) if name in TREES else (v, s) if name == 'bilstm' else fusion_cnn.inputs(f, v, s, durfrac)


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
    m, _ = oe.fit(network(name, p, X[-1].shape[1]), X, y, tr, val, augment=oe.augment_views if name == 'bilstm' else fusion_cnn.augment, seed=seed,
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
        z = np.load(path); self.y, self.ids = z['y'], z['ids']; names = '|'.join(z['check_names']) if 'checks' in z.files else ''
        self.key = hashlib.md5(('|'.join(self.ids) + str(self.y.tolist()) + names).encode()).hexdigest()[:8]
        g = np.array([group(k) for k in z['kepid']]); self.dev, self.gate, self.test = (np.where(g == n)[0] for n in ('dev', 'gate', 'test'))
        self.n = OLD + (vetting.N_CHECKS if names else 0); self._z = z; self._x = {}

    def x(self, name, n=None):
        """Inputs of a sub-model; n: how many measured values it was trained with."""
        n = n or self.n; kind = ('trees' if name in TREES else name, n)
        if kind not in self._x:
            z = self._z; s = z['scalars']; cache = f'{HOME}/tabular_{self.key}_{n}.npy'
            s = np.hstack([s, z['checks']])[:, :n] if n > OLD else s
            if name in TREES and os.path.exists(cache):
                self._x[kind] = (np.load(cache),)
            else:
                self._x[kind] = inputs(name, z['flux'], z['views'], s, z['durfrac'])
                if name in TREES:
                    np.save(cache, self._x[kind][0])
        return self._x[kind]


def in_use(name):
    p = f'{HOME}/{name}.joblib'
    return joblib.load(p) if os.path.exists(p) else None


def open_study(name, d):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    return optuna.create_study(study_name=f'{name}_{d.key}', storage=f'sqlite:///{HOME}/study.db', direction='maximize', load_if_exists=True, sampler=optuna.samplers.TPESampler(n_startup_trials=8))


def search(name, d, minutes, trials, threads):
    """Continue the stored search. Several programs may do this at once; they share the store."""
    import optuna
    study = open_study(name, d)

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


def search_together(name, d, minutes, trials, threads, programs=3):
    """The networks hardly gain from more processor cores, so several settings are tried side by side."""
    study = open_study(name, d)
    if not study.trials:
        study.enqueue_trial(START[name]); old = in_use(name)
        if old:
            study.enqueue_trial(old['params'], skip_if_exists=True)
    if name in TREES:
        search(name, d, minutes, trials, threads)
    else:
        cmd = [sys.executable, '-u', '-W', 'ignore', __file__, '--search', name, '--minutes', str(minutes), '--trials', str(-(-trials // programs)), '--threads', str(max(threads // programs, 1)), '--home', HOME, '--data', DATA]
        codes = [p.wait() for p in [subprocess.Popen(cmd) for _ in range(programs)]]; check_stop()
        if all(codes):
            raise RuntimeError(f'All searches for {name} failed (exit codes {", ".join(f"{c & 0xffffffff:#x}" for c in codes)}).')
    return study


def combine(d):
    """The system: a logistic regression on the sub-models' unseen dev predictions. A sub-model
    from before a change of data stays in; only the stars that all of them know set the weights."""
    c = {n: b for n in ORDER if (b := in_use(n)) and 'ids' in b}
    if not c:
        return {}
    known = [dict(zip(b['ids'], logit(b['oof']))) for b in c.values()]; both = [i for i in d.dev if all(d.ids[i] in k for k in known)]
    m = LogisticRegression(C=1.).fit([[k[d.ids[i]] for k in known] for i in both], d.y[both])
    tmp = f'{HOME}/system.tmp'; joblib.dump(dict(names=list(c), model=m), tmp); os.replace(tmp, f'{HOME}/system.joblib')
    p = {k: m.predict_proba(np.column_stack([logit(mean_score(n, b['models'], d.x(n, b.get('n', OLD)), i)) for n, b in c.items()]))[:, 1] for k, i in (('gate', d.gate), ('test', d.test))}
    y = d.y[d.test]; q = p['test'] >= .5
    return dict(members=list(c), gate_auc=round(roc_auc_score(d.y[d.gate], p['gate']), 4), test_auc=round(roc_auc_score(y, p['test']), 4), test_accuracy=round(accuracy_score(y, q), 4),
                false_positives_caught=round(float((~q[y == 0]).mean()), 4), planets_kept=round(float(q[y == 1].mean()), 4))


def remember_ids(d):
    """Models from before December 25 did not store which stars their predictions belong to."""
    for name in ORDER:
        b = in_use(name)
        if b and 'ids' not in b and b['data'] == hashlib.md5(('|'.join(d.ids) + str(d.y.tolist())).encode()).hexdigest()[:8]:
            store(name, dict(b, ids=d.ids[d.dev], n=OLD))


def store(name, b):
    tmp = f'{HOME}/{name}.tmp'; joblib.dump(b, tmp, compress=3); os.replace(tmp, f'{HOME}/{name}.joblib')


def turn(name, d, minutes, trials, threads):
    t0 = time.time(); old = in_use(name)
    study = search_together(name, d, minutes, trials, threads); params = study.best_params
    line = dict(time=datetime.now().isoformat(timespec='seconds'), model=name, data=d.key, stars=len(d.y), trials=len(study.trials), dev_auc=round(study.best_value, 4))
    if old and old['data'] == d.key and old['params'] == params:
        line['decision'] = 'no better settings found'
    elif study.user_attrs.get('rejected') == params:    # another try would only wait for a lucky start
        line['decision'] = 'best settings were already rejected'
    else:
        X = d.x(name); models, oof = cross_val(name, params, X, d.y, d.dev, threads, seed=1000 + len(study.trials))
        new = dict(params=params, data=d.key, models=models, oof=oof, ids=d.ids[d.dev], n=d.n); y = d.y[d.gate]; p = mean_score(name, models, X, d.gate)
        line['gate_auc'] = round(roc_auc_score(y, p), 4); ok = True
        if old:
            was = mean_score(name, old['models'], d.x(name, old.get('n', OLD)), d.gate); line['gate_auc_before'] = round(roc_auc_score(y, was), 4)
            line['surely_better'] = round(surely_better(y, p, was), 3)
            ok = line['surely_better'] >= (.95 if np.array_equal(old.get('ids'), new['ids']) else .5)       # new stars: enough not to be worse
        line['decision'] = 'accepted' if ok else 'kept the current model'
        store(name, new) if ok else study.set_user_attr('rejected', params)
    now = in_use(name)
    line['test_auc_in_use'] = round(roc_auc_score(d.y[d.test], mean_score(name, now['models'], d.x(name, now.get('n', OLD)), d.test)), 4)       # report only
    line['system'] = combine(d); line['minutes'] = round((time.time() - t0) / 60, 1)
    with open(f'{HOME}/history.jsonl', 'a', encoding='utf8') as f:
        f.write(json.dumps(line) + '\n')
    print(json.dumps(line), flush=True)


def rounds(count, minutes=60, trials=25, threads=6, rest=5, models=ORDER, before_round=lambda: None):
    """In a run without end, a model that fails is reported and gets its next chance one round later."""
    os.makedirs(HOME, exist_ok=True); n = bad = 0
    while not count or n < count:
        before_round(); d = Data(); remember_ids(d)
        failed = 0
        for name in models:
            check_stop()
            try:
                turn(name, d, minutes, trials, threads)
            except Exception as e:
                failed += 1; bad = bad + 1 if failed == len(models) else bad
                if isinstance(e, Stop) or count or bad == 3:        # three whole rounds without success: something is broken
                    raise
                traceback.print_exc(); print(f'{datetime.now():%d %b %H:%M}  {name} failed; training goes on with the next model.', flush=True)
        bad = bad if failed == len(models) else 0; n += 1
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
    s = np.hstack([s, vetting.checks(r, 10 ** (s[0, 0] - 3), 'data/raw_q10', t)[None]]); b = joblib.load(f'{HOME}/system.joblib'); p = {}
    for n in b['names']:
        m = in_use(n); p[n] = float(mean_score(n, m['models'], inputs(n, f, v, s[:, :m.get('n', OLD)], [r.koi_duration / 24 / r.koi_period]))[0])
    total = b['model'].predict_proba([[logit(q) for q in p.values()]])[0, 1]
    print(f"{koi}: {'planet' if total >= .5 else 'false positive'} (score {total:.3f}), NASA: {r.koi_disposition}\n  " + '  '.join(f'{n} {q:.3f}' for n, q in p.items()))
    if group(r.kepid) == 'dev' and koi in np.load(DATA)['ids']:
        print('  This star was used in training, so the answer is not a test.')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--rounds', type=int, default=1); ap.add_argument('--minutes', type=float, default=60, help='search time per sub-model and round')
    ap.add_argument('--trials', type=int, default=25); ap.add_argument('--threads', type=int, default=6); ap.add_argument('--models', nargs='+', choices=ORDER, default=ORDER)
    ap.add_argument('--data', default=DATA); ap.add_argument('--home', default=HOME)
    ap.add_argument('--search', choices=ORDER, help=argparse.SUPPRESS)
    ap.add_argument('--status', action='store_true'); ap.add_argument('--predict', metavar='KOI'); a = ap.parse_args(); HOME, DATA = a.home, a.data
    Data.__init__.__defaults__ = (DATA,)
    if a.status or a.predict:
        status() if a.status else predict_star(a.predict)
    elif a.search:                                      # one of the programs started by search_together
        try:
            search(a.search, Data(), a.minutes, a.trials, a.threads)
        except Stop:
            pass
    else:
        with only_one(f'{HOME}/training.lock' if HOME != 'auto/improve' else 'auto/training.lock'):
            try:
                vetting.add(DATA); rounds(a.rounds, a.minutes, a.trials, a.threads, models=a.models)
            except Stop:
                print('Stopped by auto/STOP.')
