import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
import numpy as np
from transit_views import centroid_scalars

P, T0, DUR = 5.1, 2.0, .2


def shifted(amount, seed=0):
    r = np.random.default_rng(seed)
    t = np.arange(0, 900, .0204); q = (t // 90).astype(int)
    xy = r.normal(0, 3e-4, (2, len(t))) + 2e-3 * np.sin(t / 9)          # noise + slow drift
    dip = np.abs((t - T0 + P / 2) % P - P / 2) < DUR / 2
    ang = q * np.pi / 2                                                 # telescope roll
    xy += dip * amount * np.stack([np.cos(ang), np.sin(ang)])
    return centroid_scalars(t, xy, q, P, T0, DUR, .01)


def test_neighbour_dip_is_significant_and_planet_is_not():
    moved, still = shifted(1e-3), shifted(0)
    assert moved[0] > still[0] + 1 and moved[1] > still[1] + .5


def test_shift_size_is_recovered_despite_telescope_roll():
    assert abs((10 ** (shifted(1e-3)[1] - 1) - .01) - .1) < .02         # 1e-3 px / 1% depth
