import os, subprocess, sys
import numpy as np
import pytest
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import fusion_cnn, improve, keep_training, vetting


def test_fusion_cnn_uses_every_input():
    torch.manual_seed(0); m = fusion_cnn.FusionCNN().eval()
    x = [torch.randn(3, 1, 2000), torch.randn(3, 1, 200), torch.randn(3, 4, 101), torch.randn(3, 8)]
    base = m(*x); assert base.shape == (3, 2)
    for i in range(4):
        y = list(x); y[i] = y[i] + 1.5 * torch.randn_like(y[i]); assert not torch.allclose(m(*y), base)


def test_augmentation_flips_all_views_of_a_star_together():
    torch.manual_seed(1); ramp = lambda c, n: torch.linspace(-9, 9, n).expand(64, c, n).clone()
    a, b, v, s = fusion_cnn.augment(ramp(1, 2000), ramp(1, 200), ramp(4, 101), torch.zeros(64, 8))
    up = a[:, 0, -1] > 0
    assert 0 < up.sum() < 64 and torch.equal(up, b[:, 0, -1] > 0) and all(torch.equal(up, v[:, i, -1] > 0) for i in range(4))


def test_luck_is_not_accepted_as_an_improvement():
    rng = np.random.default_rng(0); y = np.r_[np.zeros(200, int), np.ones(200, int)]
    old = y + rng.normal(0, .8, 400)
    assert improve.surely_better(y, old + rng.normal(0, .02, 400), old, 300) < .95      # same quality
    assert improve.surely_better(y, y + rng.normal(0, .3, 400), old, 300) >= .95        # clearly better


def test_groups_do_not_overlap(tmp_path):
    n = 300; f = tmp_path / 'd.npz'
    np.savez(f, y=np.arange(n) % 2, ids=np.arange(n).astype(str), kepid=np.arange(n))
    d = improve.Data(str(f)); assert sorted([*d.dev, *d.gate, *d.test]) == list(range(n)) and len(d.gate) and len(d.test)


def test_only_one_training_at_a_time(tmp_path):
    p = str(tmp_path / 'x.lock'); code = f"import sys; sys.path.insert(0, 'src'); import improve\nwith improve.only_one({p!r}): pass"
    root = os.path.join(os.path.dirname(__file__), '..')
    with improve.only_one(p):
        r = subprocess.run([sys.executable, '-c', code], cwd=root, capture_output=True, text=True); assert r.returncode and 'already running' in r.stderr
    assert subprocess.run([sys.executable, '-c', code], cwd=root).returncode == 0


def test_stop_file_and_missing_folds(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path); os.makedirs('auto'); os.makedirs(keep_training.OUT); improve.check_stop()
    open(f'{keep_training.OUT}/oe_full__0.npz', 'w').close(); assert keep_training.missing(['oe_full']) == [('oe_full', k) for k in (1, 2, 3, 4)]
    open('auto/STOP', 'w').close()
    with pytest.raises(improve.Stop):
        improve.check_stop()


def small_data(path, n=240, checks=True):
    rng = np.random.default_rng(3); y = np.arange(n) % 2; s = rng.normal(0, 1, (n, 8)).astype(np.float32); s[:, 0] += y
    extra = dict(checks=(rng.normal(0, .3, (n, vetting.N_CHECKS)) + y[:, None]).astype(np.float32), check_names=np.array(vetting.NAMES)) if checks else {}
    np.savez(path, y=y, ids=np.array([f'K{i:05d}.01' for i in range(n)]), kepid=np.arange(n), durfrac=np.full(n, .05), flux=1 + rng.normal(0, .01, (n, 2000)).astype(np.float32),
             views=rng.normal(0, .1, (n, 4, 101)).astype(np.float32), scalars=s, **extra)
    return improve.Data(str(path))


def test_old_model_stays_in_the_system_and_rejected_settings_rest(tmp_path, monkeypatch):
    monkeypatch.setattr(improve, 'HOME', str(tmp_path)); monkeypatch.chdir(tmp_path)
    p = dict(improve.START['xgb'], n_estimators=20); monkeypatch.setitem(improve.START, 'xgb', p); monkeypatch.setitem(improve.START, 'rf', dict(improve.START['rf'], n_estimators=20))
    old = small_data(tmp_path / 'a.npz', checks=False); assert old.n == 8
    for name in improve.TREES:
        improve.turn(name, old, 1, 1, 2)
    d = small_data(tmp_path / 'b.npz'); assert d.n == 8 + vetting.N_CHECKS and d.key != old.key
    improve.turn('xgb', d, 1, 1, 2); lines = [improve.json.loads(l) for l in open(tmp_path / 'history.jsonl')]
    assert lines[-1]['decision'] == 'accepted' and lines[-1]['system']['members'] == ['xgb', 'rf']      # rf still has 8 values
    monkeypatch.setattr(improve, 'surely_better', lambda *a: .5); monkeypatch.setattr(improve, 'search', lambda *a: None)
    study = improve.open_study('xgb', d); b = improve.in_use('xgb'); improve.store('xgb', dict(b, params={})); decisions = []
    for _ in range(2):
        improve.turn('xgb', d, 1, 1, 2); decisions.append(improve.json.loads(open(tmp_path / 'history.jsonl').readlines()[-1])['decision'])
    assert decisions == ['kept the current model', 'best settings were already rejected']


def test_endless_training_survives_a_failed_search(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(improve, 'HOME', str(tmp_path)); monkeypatch.chdir(tmp_path); monkeypatch.setattr(improve, 'Data', lambda: None); monkeypatch.setattr(improve, 'remember_ids', lambda d: None)
    done = []

    def turn(name, *a):
        if name == 'bilstm':
            raise RuntimeError('no memory')
        done.append(name)
        if len(done) == 6:
            raise improve.Stop
    monkeypatch.setattr(improve, 'turn', turn)
    with pytest.raises(improve.Stop):
        improve.rounds(0, rest=0)
    assert done == ['xgb', 'rf', 'cnn'] * 2 and capsys.readouterr().out.count('bilstm failed') == 2
    with pytest.raises(RuntimeError):
        improve.rounds(1, rest=0)                       # a single round reports the failure
    tries = []; monkeypatch.setattr(improve, 'turn', lambda name, *a: tries.append(name) or 1 / 0)
    with pytest.raises(ZeroDivisionError):
        improve.rounds(0, rest=0)
    assert len(tries) == 12                             # nothing works any more: give up after three rounds


def test_failed_search_programs_report_their_exit_codes(tmp_path, monkeypatch):
    monkeypatch.setattr(improve, 'HOME', str(tmp_path)); monkeypatch.chdir(tmp_path); d = small_data(tmp_path / 'a.npz')
    monkeypatch.setattr(improve.subprocess, 'Popen', lambda cmd: type('P', (), dict(wait=lambda self: 0xC0000005))())
    with pytest.raises(RuntimeError, match='0xc0000005'):
        improve.search_together('bilstm', d, 1, 1, 6)


def fake_transits(odd=.01, even=.01, second=0., period=5., dur=.2):
    t = np.arange(131, 900, .0204); rng = np.random.default_rng(0); n = np.round((t - 133) / period); f = 1 + rng.normal(0, 2e-4, len(t))
    x = np.abs(t - 133 - n * period); f[(x < dur / 2) & (n % 2 == 1)] -= odd; f[(x < dur / 2) & (n % 2 == 0)] -= even
    f[np.abs((t - 133) % period - .3 * period) < dur / 2] -= second
    return dict(zip(vetting.NAMES, vetting.curve_checks(t, f, period, 133., dur, 1.)))


def test_checks_notice_eclipsing_stars():
    planet, uneven, other = fake_transits(), fake_transits(even=.008), fake_transits(second=.003)
    assert uneven['odd/even difference'] > planet['odd/even difference'] + 1 and uneven['change from transit to transit'] > planet['change from transit to transit'] + 1
    assert other['strongest other dip'] > planet['strongest other dip'] + 1 and abs(other['place of the other dip'] - (.2 * 4 - 1)) < .05
    assert vetting.curve_checks(np.arange(10.), np.ones(10), 500., 1., .1, 1.).tolist() == [0] * 9


def test_same_times_only_counts_other_stars():
    import pandas as pd
    e = pd.DataFrame(dict(kepid=[1, 2, 3], koi_period=[10.0, 10.00001, 7.3], koi_time0bk=[135., 145.001, 133.], koi_depth=[100., 90000., np.nan]))
    match = vetting.same_times(10., 135., .2, 1e-4, 1, e); alone = vetting.same_times(10., 135., .2, 1e-4, 1, e[e.kepid != 2])
    assert match[0] < -.5 and match[1] > 1 and alone.tolist() == [.5, 0]
    assert vetting.same_times(20., 145., .2, 1e-4, 1, e)[0] < 0                                # half the period
    assert np.isfinite(vetting.same_times(7.3, 133., .2, 1e-4, 1, e)).all()                    # no depth in the list
