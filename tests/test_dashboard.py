"""The dashboard must show the models' own answers, and nothing invented."""
import glob, http.client, json, os, re, shutil, subprocess, sys, threading
import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [f'{ROOT}/src', f'{ROOT}/prototype']
import dashboard as db
import server

EXAMPLES = sorted(glob.glob(f'{ROOT}/results/stars/*.json'))
read = lambda p: json.load(open(p, encoding='utf8'))


def test_example_stars_carry_scores_of_models_that_never_saw_them():
    """stars.csv holds the predictions of the training itself; the page computes them again."""
    assert len(EXAMPLES) >= 40
    for d in map(read, EXAMPLES):
        s = db.known().loc[d['id']]; p = {n: q['prob'] for n, q in d['model_preds'].items()}
        for name, col in zip(db.NAMES, ('combined', 'xgb', 'rf', 'bilstm', 'cnn', 'thesis')):
            assert p[name] == pytest.approx(s[col], abs=.02), (d['id'], name)
        assert d['verdict']['prob'] == p[db.ALL] and db.combined(p) == pytest.approx(p[db.ALL], abs=5e-3)
        assert d['label'] == ('planet' if s.planet else 'false_positive')


def test_examples_include_wrong_verdicts():
    wrong = [d['id'] for d in map(read, EXAMPLES) if (d['verdict']['pred'] == 'planet') != (d['label'] == 'planet')]
    assert len(EXAMPLES) == 50 and len(wrong) == 3          # the guide and the help page name these numbers


def test_scores_on_the_page_come_from_the_test_stars_only():
    s = db.known(); s = s[s.group == 'test']
    for name, col in (('Combined system', 'combined'), ('Best system of the thesis', 'thesis')):
        assert db.metrics()[name]['accuracy'] == pytest.approx(((s[col] >= .5) == (s.planet == 1)).mean(), abs=1e-3)


def test_versions_keep_training_stars_apart():
    s = db.known(); row = lambda koi, kepid: pd.Series(dict(kepoi_name=koi, kepid=kepid))
    dev = s[s.group == 'dev'].iloc[0]
    assert db.versions(row(dev.name, dev.kepid))[:2] == ([dev.fold], [dev.thesis_fold])
    folds, _, text = db.versions(row('K99999.02', dev.kepid)); assert folds == [dev.fold] and dev.name in text      # another signal of a training star
    assert list(db.versions(row('K99999.01', -1))[0]) == [0, 1, 2]
    test = s[s.group == 'test'].iloc[0]; assert list(db.versions(row(test.name, test.kepid))[0]) == [0, 1, 2]


def test_forest_as_numbers_gives_the_answers_of_scikit_learn():
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    rng = np.random.default_rng(0); X = rng.normal(size=(300, 6)); y = (X[:, 0] + rng.normal(size=300) > 0).astype(int)
    for kind in (ExtraTreesClassifier, RandomForestClassifier):
        m = kind(20, class_weight='balanced', random_state=0).fit(X, y); mine = db.Forest(db.Forest.numbers(m, 0), 0); new = rng.normal(size=(50, 6))
        assert [mine.predict(x) for x in new] == pytest.approx(m.predict_proba(new)[:, 1], abs=1e-9)


def test_new_star_is_scored_by_all_versions():
    rng = np.random.default_rng(0); flux = (1 + rng.normal(0, 1e-4, 2000)).astype(np.float32); flux[990:1010] -= .001
    x = np.linspace(-2.5, 2.5, 101); dip = -(np.abs(x) < .5).astype(np.float32); views = np.stack([dip, dip, dip, 0 * dip])
    ask = lambda folds: db.explain(flux, views, np.zeros(8, np.float32), np.zeros(11, np.float32), .01, folds, range(5))
    p, e = ask(range(3)); one = [ask([k])[0] for k in range(3)]
    for name in (db.XGB, db.RF, db.BI, db.CNN):
        assert p[name] == pytest.approx(np.mean([q[name] for q in one]), abs=1e-5)
    assert set(p) == set(db.NAMES) and all(0 <= v <= 1 for v in p.values())
    assert e['attention'].sum(1) == pytest.approx(np.ones(4), abs=1e-4) and e['gradcam'].min() >= 0


@pytest.fixture(scope='module')
def ask():
    s = server.make_server(0); threading.Thread(target=s.serve_forever, daemon=True).start()
    def get(path, **headers):
        c = http.client.HTTPConnection('127.0.0.1', s.server_port, timeout=30); c.request('GET', path, headers={'Host': 'localhost', **headers})
        r = c.getresponse(); return r.status, r.read()
    yield get
    s.shutdown(); s.server_close()


def test_server_sends_page_and_stars(ask):
    assert ask('/exoplanet_prototype.html')[0] == 200
    code, body = ask('/stars'); assert code == 200 and len(json.loads(body)) == len(EXAMPLES)


def test_server_analyses_only_valid_requests_from_its_own_page(ask, monkeypatch):
    seen = []
    def fake(koi):
        seen.append(koi)
        if koi == 'K99999.01':
            raise db.NotFound('not there')
        return {'id': koi}
    monkeypatch.setattr(db, 'analyse', fake)
    assert ask('/analyze?koi=k00069.01') == (200, b'{"id": "K00069.01"}')
    assert ask('/analyze?koi=K99999.01')[0] == 404
    assert ask('/analyze?koi=../../x')[0] == 400
    assert ask('/analyze?koi=K00070.01', **{'Sec-Fetch-Site': 'cross-site'})[0] == 403
    assert ask('/analyze?koi=K00070.01', Host='evil.example')[0] == 403
    assert ask('/nasa-proxy?url=https://example.com/exoplanetarchive.ipac.caltech.edu')[0] == 403
    assert seen == ['K00069.01', 'K99999.01']


def test_progress_follows_the_real_steps(ask, monkeypatch):
    import build_dataset as bd, vetting
    koi = db.known().index[0]; seen = []; look = lambda: seen.append(json.loads(ask(f'/progress?koi={koi}')[1]))
    row = pd.DataFrame([dict(kepoi_name=koi, koi_period=3., koi_time0bk=1., koi_duration=2., koi_disposition="CONFIRMED")]).set_index('kepoi_name', drop=False)
    t = np.arange(0, 80, .02); f = np.where(np.abs((t - 1 + 1.5) % 3 - 1.5) < 1 / 24, .99, 1.)     # a 1% dip every 3 days
    def prepare(row, quarters, cache, progress):
        for i in range(4):
            progress(i, 3, [t] * i, [f] * i); look()
        return np.ones(2000), None, np.zeros(8)
    monkeypatch.setattr(db, 'table', lambda: row); monkeypatch.setattr(bd, 'prepare', prepare)
    monkeypatch.setattr(bd, 'add_star_properties', lambda d, cache: d.assign(radius=1., teff=5000.))
    monkeypatch.setattr(db, 'payload', lambda row, flux, views, scalars, checks, tell: tell('Running XGBoost', .82, 3) or look() or {'origin': ''})
    monkeypatch.setattr(vetting, 'checks', lambda *a: None)
    db.analyse(koi)
    assert [s['text'][-11:] for s in seen[:3]] == ['file 1 of 3', 'file 2 of 3', 'file 3 of 3']
    assert 'curve' not in seen[0] and seen[0]['star_params']['period'] == 3 and [s['files'] for s in seen[:4]] == [[0, 3], [1, 3], [2, 3], [3, 3]]
    c = seen[1]['curve']; assert len(c) == 400 and min(c) == pytest.approx(.99, abs=1e-3) and abs(int(np.argmin(c)) - 200) < 8
    assert [s['stage'] for s in seen] == [1, 1, 1, 2, 3] and len(seen[4]['curve']) == 2000
    shares = [s['share'] for s in seen]; assert shares == sorted(shares) and 0 < shares[0] and shares[-1] < 1
    assert json.loads(ask(f'/progress?koi={koi}')[1]) == {} == db.steps      # finished: nothing left behind


def test_server_answers_when_its_window_is_gone(ask, monkeypatch):
    class Gone:
        def write(self, text): raise OSError(233, "No process is on the other end of the pipe")
        flush = lambda self: self.write("")
    monkeypatch.setattr(db, "analyse", lambda koi: {"id": koi})
    monkeypatch.setattr(sys, "stdout", Gone()); monkeypatch.setattr(sys, "stderr", Gone())
    assert ask("/analyze?koi=K00001.01")[0] == 200
    def broken(koi): raise RuntimeError("no network")
    monkeypatch.setattr(db, "analyse", broken)
    assert ask("/analyze?koi=K00001.01")[0] == 502


def test_single_file_is_up_to_date():
    assert open(db.SINGLE, encoding='utf8').read() == db.single_file(), 'run: python src/dashboard.py --single-file'


def test_starter_recognises_a_running_dashboard():
    s = server.make_server(0); port = s.server_port; threading.Thread(target=s.serve_forever, daemon=True).start()
    assert server.running(port) is True
    s.shutdown(); s.server_close()
    assert server.running(port) is None


def test_starter_installs_all_that_the_dashboard_needs():
    start = open(f'{ROOT}/start_dashboard.cmd', encoding='ascii').read()
    asked = set(re.findall(r"'(\w+)'", re.search(r'set "HAS=.*', start)[0]))
    listed = {line.split('==')[0] for line in open(f'{ROOT}/requirements-dashboard.txt') if '==' in line}
    assert listed == {n.replace('sklearn', 'scikit-learn') for n in asked} | {'msvc-runtime'}
    labels = {w.lower() for w in re.findall(r'^:(\w+)', start, re.M)}
    assert {w.lower() for w in re.findall(r'(?:goto|call) :?(\w+)', start)} <= labels          # every jump has a target


@pytest.mark.skipif(not shutil.which('node'), reason='needs Node.js to run the page code')
def test_page_opens_the_last_signal_again():
    page = open(db.PAGE, encoding='utf8').read()
    code = ''.join(re.search(rf'(async )?function {f}\(.*?\n}}\n', page, re.S)[0] for f in ('loadExamples', 'lastOpened', 'rememberOpened'))
    run = """const store = {}, localStorage = {getItem: k => store[k] ?? null, setItem: (k, v) => { store[k] = v; }}, document = {querySelector: () => null};
      let loaded, current; const rebuildList = () => {}, verdictOf = d => d, exampleStars = async () => [{id: 'A', label: 'planet', pred: 'planet'}, {id: 'B'}];
      const selectResult = id => { current = loaded[id]; rememberOpened(current); };
      const visit = async () => { loaded = {}; current = null; await loadExamples(); return current.id; };
      (async () => { const seen = [await visit()]; selectResult('B'); seen.push(await visit()); loaded.C = {id: 'C'}; selectResult('C'); seen.push(await visit());
        store.lastSignal = '{broken'; seen.push(await visit());
        store.lastSignal = JSON.stringify({id: 'D', final: true, model_preds: {}}); seen.push(await visit()); console.log(seen.join()); })();"""
    assert subprocess.run(['node', '-e', code + run], capture_output=True, text=True, check=True).stdout.strip() == 'A,B,C,A,A'          # D: scored by the earlier models


def test_page_invents_no_data():
    page = open(f'{ROOT}/prototype/exoplanet_prototype.html', encoding='utf8').read()
    assert 'Math.random' not in page and 'ynthetic' not in page


@pytest.mark.skipif(not shutil.which('node'), reason='needs Node.js to run the page code')
def test_smooth_line_keeps_the_depth_of_the_transit():
    page = open(db.PAGE, encoding='utf8').read(); code = re.search(r'function smoothLine.*?\n}\n', page, re.S)[0]
    stars = []
    for d in map(read, EXAMPLES):
        s = d['star_params']; stars.append(dict(y=d['flux'], w=2000 * s['duration'] / 24 / s['period']))
    run = 'const s=JSON.parse(require("fs").readFileSync(0));console.log(JSON.stringify(s.map(o=>smoothLine(o.y,o.w,999.5,true))))'
    lines = json.loads(subprocess.run(['node', '-e', code + run], input=json.dumps(stars), capture_output=True, text=True, check=True).stdout)
    far, kept = np.abs(np.arange(2000) - 999.5), []
    for o, line in zip(stars, lines):
        y, core, off = np.array(o['y']), far <= max(1, o['w'] / 4), far > 1.5 * o['w']
        depth = y[off].mean() - y[core].mean()
        if depth > 5 * y[off].std() / np.sqrt(max(3, o['w'] / 2)):          # clear dips only
            kept.append((np.mean(np.array(line)[off]) - np.mean(np.array(line)[core])) / depth)
    assert len(kept) > 25 and .85 < min(kept) and max(kept) < 1.15 and abs(np.median(kept) - 1) < .02
