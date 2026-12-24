"""The retraining loop, on simulated stars and without network access."""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
import numpy as np
import pandas as pd
import pytest
import torch
import auto_train as at

ARGS = argparse.Namespace(grow=30, trials=1, members=2, epochs=4)


@pytest.fixture
def world(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    n = 400
    table = pd.DataFrame(dict(kepoi_name=[f'K{i:05d}.01' for i in range(n)], kepid=np.arange(n) + 10 ** 6,
                              koi_disposition=np.where(np.arange(n) % 2, 'CONFIRMED', 'FALSE POSITIVE')))
    offline = set()

    def prepare(row, quarters, cache):
        if row.kepid in offline:
            raise ConnectionError('offline')
        r = np.random.default_rng(row.kepid)
        v = r.normal(0, .2, (4, 101)); v[:3, 40:60] -= 1
        if row.koi_disposition != 'CONFIRMED':
            v[3, 40:60] -= .5
        return None, v.astype(np.float32), r.normal(size=8).astype(np.float32)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(at.bd, 'fetch_table', lambda **k: table.copy())
    monkeypatch.setattr(at.bd, 'prepare', prepare)
    return table, offline


def test_groups_never_change_and_are_disjoint():
    g = [at.group(k) for k in range(5000)]
    assert g == [at.group(k) for k in range(5000)]
    assert .62 < g.count('dev') / 5000 < .68 and .17 < g.count('test') / 5000 < .23


def test_two_cycles_remember_grow_and_gate(world):
    table, _ = world
    at.cycle(ARGS)
    first = set(pd.read_csv('auto/stars.csv').kepoi_name)
    gone = sorted(first)[0]                                   # NASA withdraws one label
    table.drop(table.index[table.kepoi_name == gone], inplace=True)
    at.cycle(ARGS)
    second, h = set(pd.read_csv('auto/stars.csv').kepoi_name), at.history()
    assert first - {gone} <= second and gone not in second and len(second) == 119
    assert h[0]['accepted'] and h[1]['champion_gate_auc'] is not None
    assert h[1]['accepted'] == (h[1]['gate_auc'] >= h[1]['champion_gate_auc'])


def test_worse_model_is_rejected(world, monkeypatch):
    at.cycle(argparse.Namespace(**{**vars(ARGS), 'epochs': 12}))
    before = open('auto/champion.pt', 'rb').read()
    real = at.ensemble

    def broken(*a, **k):                                      # a model that learned nothing useful
        models, auc = real(*a, **k)
        for m in models:
            for q in m.parameters():
                q.data.mul_(-1)
        return models, auc
    monkeypatch.setattr(at, 'ensemble', broken)
    at.cycle(ARGS)
    assert at.history()[-1]['accepted'] is False
    assert open('auto/champion.pt', 'rb').read() == before


def test_partial_download_changes_nothing(world):
    table, offline = world
    offline.update(table.kepid[::3])
    with pytest.raises(SystemExit, match='nothing changed'):
        at.cycle(ARGS)
    assert not os.path.exists('auto/stars.csv') and not os.path.exists('auto/champion.pt')
