import os, subprocess, sys
import numpy as np
import pytest
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import fusion_cnn, improve, keep_training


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
