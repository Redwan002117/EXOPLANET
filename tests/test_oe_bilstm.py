"""Run with: python -m pytest tests -q"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score
from oe_bilstm import OddEvenBiLSTM, augment_views, fit, predict
from transit_views import detrend, diagnostic_views, phase_fold

P, T0, DUR = 7.3, 132.1, 0.2


def star(odd=.007, even=.007, sec=0., seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(0, 900, .0204); t = t[(t % 90) > 1]
    f = 1 + .004 * np.sin(2 * np.pi * t / 13) + rng.normal(0, 3e-4, len(t))
    n = np.round((t - T0) / P)
    f -= np.where(np.abs(t - T0 - n * P) < DUR / 2, np.where(n % 2 == 0, even, odd), 0)
    f -= np.where(np.abs(((t - T0) / P) % 1 - .5) * P < DUR / 2, sec, 0)
    return t, detrend(t, f, P, T0, DUR)


def centre(v):
    return np.median(v[:, 46:55], axis=1)


def test_fold_recovers_depth_and_phase():
    x, f = phase_fold(*star(.01, .01), P, T0)
    dip = f < 0.995
    assert abs(x[dip].mean() - .5) < .005 and abs(1 - np.median(f[dip]) - .01) < .001


def test_planet_views():
    assert np.allclose(centre(diagnostic_views(*star(), P, T0, DUR)), [-1, -1, -1, 0], atol=.12)


def test_views_expose_eclipsing_binaries():
    _, odd, even, _ = centre(diagnostic_views(*star(.010, .004), P, T0, DUR))
    assert odd / even > 2
    assert centre(diagnostic_views(*star(sec=.0035), P, T0, DUR))[3] < -.4


def test_odd_even_order_does_not_matter():
    m, v = OddEvenBiLSTM().eval(), torch.randn(5, 4, 101)
    assert torch.allclose(m(v), m(v[:, [0, 2, 1, 3]]), atol=1e-6)


def test_attention_is_a_distribution():
    a = OddEvenBiLSTM().attention(torch.randn(3, 4, 101))
    assert a.shape == (3, 4, 101) and torch.allclose(a.sum(-1), torch.ones(3, 4), atol=1e-5)


@pytest.mark.parametrize('odd_even,ok', [(True, lambda a: a > .9), (False, lambda a: a < .75)])
def test_only_the_odd_even_branch_learns_odd_even_differences(odd_even, ok):
    """Classes differ ONLY in odd/even depth: the branch must matter, and without it
    the score must stay near chance (otherwise labels would be leaking)."""
    torch.set_num_threads(2)
    r = np.random.default_rng(0); n = 300; y = np.arange(n) % 2
    box = -1. * (np.abs(np.linspace(-2.5, 2.5, 101)) < .5)
    d = np.where(y == 1, 0, r.choice([-.4, .4], n))
    v = np.stack([np.stack([box, box * (1 + k), box * (1 - k), 0 * box]) for k in d])
    v = (v + r.normal(0, .15, v.shape)).astype(np.float32)
    torch.manual_seed(0)
    m, _ = fit(OddEvenBiLSTM(use_odd_even=odd_even, use_secondary=False), (v,), y,
               np.arange(160), np.arange(160, 200), augment=augment_views, epochs=40)
    assert ok(roc_auc_score(y[200:], predict(m, v[200:])))
