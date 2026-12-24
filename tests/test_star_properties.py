import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
import numpy as np
import pandas as pd
import pytest
import build_dataset as bd
from transit_views import star_scalars


def test_object_size_matches_known_physics():
    earth, jupiter = star_scalars(1, 5772, 8.4e-5), star_scalars(1, 5772, .0105)
    assert abs(10 ** (earth[2] + .7) - 1) < .05 and abs(10 ** (jupiter[2] + .7) - 11.2) < .3


def fake_nasa(monkeypatch, star_text):
    koi = pd.DataFrame(dict(kepoi_name=['A', 'B', 'C'], kepid=[1, 2, 3], koi_period=5., koi_time0bk=1., koi_duration=3.,
                            koi_depth=100., koi_model_snr=50., koi_disposition=['CONFIRMED', 'FALSE POSITIVE', 'FALSE POSITIVE']))
    calls = []
    def get(url, params):
        calls.append(url)
        class R: text = koi.to_csv(index=False) if url == bd.TAP else star_text
        return R
    monkeypatch.setattr(bd, '_get', get)
    return calls


def test_placeholder_stars_are_left_out_and_values_cached(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    calls = fake_nasa(monkeypatch, 'kepid,radius,teff,prov_sec\n1,0.9,5500,DSEP\n2,1.2,6000,DSEP\n3,1,5780,Solar\n 2026-12-23 nstedapi  END\n')
    t = bd.fetch_table()
    assert sorted(t.kepoi_name) == ['A', 'B'] and np.isfinite(t.radius).all()
    assert len(bd.fetch_table(firm_only=False)) == 3
    assert calls.count(bd.STARS) == 1                       # second call answered from the cache


def test_catalogue_error_stops_instead_of_dropping_every_star(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    fake_nasa(monkeypatch, 'ERROR: service unavailable')
    with pytest.raises(RuntimeError, match='unavailable'):
        bd.fetch_table()
