"""Standard checks of a transit signal that the views and the first eight measured values lack.

All come from the light curve, except the last two: they ask whether a signal on ANOTHER
star repeats at the same times, which means that both dips have one source and at least one
of the stars only catches its light. That uses the times in NASA's list, never a label.
"""
import os
from multiprocessing import Pool
from types import SimpleNamespace
import numpy as np
import pandas as pd
from transit_views import _offset, detrend

NAMES = ['strength of the signal', 'number of transits', 'odd/even difference', 'strongest other dip', 'size of the other dip', 'place of the other dip',
         'change from transit to transit', 'V shape', 'length for this star', 'same times on another star', 'depth on the other star']
N_CHECKS, FIRST, LAST = len(NAMES), 130., 1590.         # start and end of the mission, in the time of the light curves


def curve_checks(t, f, period, t0, dur, radius):
    """The first nine checks, from a detrended light curve."""
    x = _offset(t, period, t0) / dur; inside = np.abs(x) < .4; near = (np.abs(x) > .75) & (np.abs(x) < 2.5)
    if inside.sum() < 3 or near.sum() < 5:
        return np.zeros(9, np.float32)
    away = np.abs(x) > 1; base = np.median(f[near]); noise = 1.4826 * np.median(np.abs(f[away] - np.median(f[away]))) + 1e-7
    drop = base - f; depth = max(drop[inside].mean(), 1e-7); n = np.round((t - t0) / period).astype(int)
    d = pd.DataFrame(dict(n=n[inside], v=drop[inside])).groupby('n').v.agg(['mean', 'size']); d = d[d['size'] >= 2]
    err = noise / np.sqrt(d['size']); w = 1 / err ** 2; odd = d.index.values % 2 == 1
    parts = [((d['mean'] * w)[k].sum() / w[k].sum(), w[k].sum() ** -.5) for k in (odd, ~odd)] if odd.any() and (~odd).any() else [(0, 1), (0, 1)]
    odd_even = abs(parts[0][0] - parts[1][0]) / np.hypot(parts[0][1], parts[1][1])
    change = (((d['mean'] - np.average(d['mean'], weights=w)) / err) ** 2).sum() / (len(d) - 1) if len(d) > 1 else 1.
    # the deepest dip of the same length anywhere else in the orbit
    bins = int(np.clip(3 * period / dur, 9, 3000)); phase = ((t - t0) / period) % 1; i = np.minimum((phase * bins).astype(int), bins - 1)
    s, c = np.bincount(i, drop, bins), np.bincount(i, minlength=bins); three = lambda a: a + np.roll(a, 1) + np.roll(a, -1)
    s, c = three(s), three(c); at = np.arange(bins) + .5; far = np.minimum(at, bins - at) / bins * period / dur > 1.5; ok = far & (c >= 5)
    other = np.where(ok, s / np.maximum(c, 1), 0); z = np.where(ok, other / (noise / np.sqrt(np.maximum(c, 1))), 0); k = int(z.argmax())
    centre, side = drop[np.abs(x) < .15], drop[(np.abs(x) > .3) & (np.abs(x) < .45)]
    shape = side.mean() / depth if len(side) and len(centre) else .5
    usual = .13 * (period / 10) ** (1 / 3) * max(radius, .05) ** (2 / 3)          # a central transit in days, for a normal star
    log = lambda v: np.log10(max(v, 0) + .1)
    return np.array([log(depth / noise * inside.sum() ** .5) - 1.5, np.log10(max(len(d), 1)) - 1.5, log(odd_even), log(z[k]) - .5, log(other[k] / depth),
                     abs(at[k] / bins - .5) * 4 - 1, log(change), np.clip(shape, -1, 2), np.log10(dur / usual)], np.float32)


def same_times(period, t0, dur, depth, kepid, everyone):
    """Smallest distance in time between this signal and one on another star, over the whole
    mission and in transit lengths; and how much deeper the other one is."""
    e = everyone[everyone.kepid != kepid]; P, T = e.koi_period.values, e.koi_time0bk.values; best, who = np.inf, -1
    for r in (.5, 1., 2.):                              # the other list may hold half or twice the true period
        close = np.where(np.abs(P * r / period - 1) < .002)[0]
        if len(close):
            p, q, gap = P[close], period, []; short = np.minimum(p, q)
            for end in (FIRST, LAST):
                mine = t0 + np.round((end - t0) / q) * q; theirs = T[close] + np.round((mine - T[close]) / p) * p
                gap.append(np.abs((mine - theirs + short / 2) % short - short / 2))
            g = np.maximum(*gap) / dur; j = int(g.argmin())
            if g[j] < best:
                best, who = float(g[j]), close[j]
    if best > 3:
        return np.array([.5, 0], np.float32)
    deeper = np.log10(max(e.koi_depth.values[who], 1) / max(depth * 1e6, 1))      # nan if NASA lists no depth
    return np.array([np.log10(best + .01), np.nan_to_num(np.clip(deeper, -3, 3) / 2)], np.float32)


def checks(row, depth, cache, everyone):
    """All checks of one signal, from the stored light curve of its star."""
    dur = row.koi_duration / 24
    with np.load(f'{cache}/{int(row.kepid)}.npz') as z:
        t, f = z['t'], z['f'].astype(float)
    return np.concatenate([curve_checks(t, detrend(t, f, row.koi_period, row.koi_time0bk, dur), row.koi_period, row.koi_time0bk, dur, row.radius),
                           same_times(row.koi_period, row.koi_time0bk, dur, depth, row.kepid, everyone)])


def _start(everyone):
    _start.everyone = everyone


def _one(job):
    row, depth, cache = job
    return checks(SimpleNamespace(**row), depth, cache, _start.everyone)


def add(path, cache='data/raw_q10', processes=5):
    """Put the checks of every signal into the dataset, once. Nothing else in it changes."""
    with np.load(path) as z:
        if 'checks' in z.files and list(z['check_names']) == NAMES:
            return
        d = {k: z[k] for k in z.files}
    import build_dataset as bd
    everyone = bd.fetch_table(firm_only=False)
    rows = everyone.drop_duplicates('kepoi_name').set_index('kepoi_name', drop=False).loc[d['ids']].to_dict('records')
    jobs = [(r, 10 ** (s[0] - 3), cache) for r, s in zip(rows, d['scalars'])]
    with Pool(processes, _start, (everyone[['kepid', 'koi_period', 'koi_time0bk', 'koi_depth']],)) as p:
        d['checks'] = np.stack(p.map(_one, jobs, chunksize=20))
    d['check_names'] = np.array(NAMES); when = os.path.getmtime(path)
    np.savez_compressed(path + '.tmp.npz', **d); os.utime(path + '.tmp.npz', (when, when))      # the age of the labels stays
    os.replace(path + '.tmp.npz', path); print(f'added {N_CHECKS} checks to {path}', flush=True)


if __name__ == '__main__':
    import sys
    add(sys.argv[1])
