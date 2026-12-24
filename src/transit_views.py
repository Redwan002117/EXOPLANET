"""Light-curve preparation for the exoplanet classifiers.

detrend -> phase_fold gives the 2000-point global curve used by the CNN and the
feature-based models. diagnostic_views gives the four short sequences read by the
Odd-Even BiLSTM (see oe_bilstm.py).
"""
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

VIEW_LEN = 101            # points per diagnostic view
VIEW_HALF_WIDTH = 2.5     # half-width of a view, in transit durations
VIEW_NAMES = ('primary', 'odd', 'even', 'secondary')


def _offset(t, period, t0):
    """Time from the nearest transit centre, in days."""
    return (t - t0 + 0.5 * period) % period - 0.5 * period


def detrend(t, f, period, t0, dur):
    """Remove slow trends BEFORE folding. Primary AND secondary windows are hidden
    from the filter: left visible, it removes about 40% of a secondary eclipse."""
    in_tr = ((np.abs(_offset(t, period, t0)) < 0.75 * dur)
             | (np.abs(_offset(t, period, t0 + 0.5 * period)) < 0.75 * dur))
    out = np.ones_like(f)
    cad = np.median(np.diff(t))
    for seg in np.split(np.arange(len(t)), np.where(np.diff(t) > 0.5)[0] + 1):
        ok = seg[~in_tr[seg]]
        if len(ok) < 10:
            out[seg] = f[seg] / np.median(f[seg])
            continue
        base = np.interp(t[seg], t[ok], f[ok])
        win = int(max(5 * dur, 1.0) / cad) | 1
        win = min(win, len(seg) if len(seg) % 2 else len(seg) - 1)
        out[seg] = f[seg] / savgol_filter(base, win, 2)
    return out


def phase_fold(t, f, period, t0, bins=2000):
    """Fold on the period with the transit at phase 0.5, median per bin."""
    phase = ((t - t0) / period + 0.5) % 1.0
    idx = np.minimum((phase * bins).astype(int), bins - 1)
    med = pd.Series(f).groupby(idx).median()
    centres = (np.arange(bins) + 0.5) / bins
    return centres, np.interp(centres, centres[med.index], med.values)


def _bin_view(dt, f, half, n):
    keep = np.abs(dt) < half
    if keep.sum() < 5:
        return np.ones(n)
    idx = np.minimum(((dt[keep] + half) / (2 * half) * n).astype(int), n - 1)
    med = pd.Series(f[keep]).groupby(idx).median()
    return np.interp(np.arange(n), med.index, med.values)


def diagnostic_views(t, f, period, t0, dur, n=VIEW_LEN, return_depth=False):
    """Four aligned views of a detrended light curve, shape (4, n).

    primary    all transits folded together
    odd, even  only every other transit; different depths mean two different
               eclipses, i.e. an eclipsing binary folded at half its true period
    secondary  the same window half an orbit later; a dip there means the
               companion gives off its own light

    All four are divided by the PRIMARY depth, so depth differences survive.
    Bins are laid out in units of transit duration, not of orbital phase, so a
    300-day planet is sampled as finely as a 3-day one.
    """
    half = min(VIEW_HALF_WIDTH * dur, 0.5 * period)
    dt = _offset(t, period, t0)
    is_odd = np.round((t - t0) / period).astype(int) % 2 == 1
    views = np.stack([
        _bin_view(dt, f, half, n),
        _bin_view(dt[is_odd], f[is_odd], half, n),
        _bin_view(dt[~is_odd], f[~is_odd], half, n),
        _bin_view(_offset(t, period, t0 + 0.5 * period), f, half, n),
    ])
    x = np.linspace(-half, half, n) / dur
    outside = views[0][np.abs(x) > 0.75] if (np.abs(x) > 0.75).sum() > 5 else views[0]
    base = np.median(outside)
    noise = 1.4826 * np.median(np.abs(outside - base))
    depth = base - np.median(views[0][np.abs(x) < 0.25])
    out = ((views - base) / max(depth, noise, 1e-6)).clip(-5, 5).astype(np.float32)
    return (out, float(depth)) if return_depth else out


def signal_scalars(depth, period, dur):
    """Size of the signal, which scaling removes from the views: log depth, period and
    duration. Shifted by fixed constants, so nothing is fitted to the data."""
    return np.stack([np.log10(np.clip(depth, 1e-6, 1)) + 3, np.log10(period) - 1,
                     np.log10(dur) + 0.9], axis=-1).astype(np.float32)


N_SCALARS = 8           # signal (3) + centroid (2) + star (3): the order prepare() returns


def star_scalars(radius, teff, depth):
    """Log star radius (Suns), temperature, and log size of the transiting object
    (Earths): the same depth means a planet on a small star, another star on a big one."""
    size = np.log10(109.1 * radius * np.sqrt(np.clip(depth, 1e-6, 1)))
    return np.array([np.log10(radius), (teff - 5500) / 1000, size - 0.7], np.float32)


def centroid_scalars(t, xy, q, period, t0, dur, depth):
    """Does the light's position move during the dip? A dip caused by a neighbouring star
    shifts the centre of light on the detector; a planet of the target hardly does.
    Two numbers: how significant the shift is, and how far away its source seems.

    Each transit is compared with the points just before and after it, which removes
    slow drifts. Shifts are combined per quarter, because the telescope turns by 90
    degrees every quarter and the same shift then points another way on the detector.
    """
    n = np.round((t - t0) / period); x = np.abs(t - t0 - n * period) / dur
    chi2 = dof = 0.0; shift = []
    for k in np.unique(q):
        d = []
        for m in np.unique(n[(q == k) & (x < .35)]):
            here = (q == k) & (n == m)
            a, b = here & (x < .35), here & (x > .75) & (x < 2)
            if b.sum() >= 3:
                d.append(np.median(xy[:, a], axis=1) - np.median(xy[:, b], axis=1))
        if len(d) >= 3:
            d = np.array(d); mean = d.mean(0); var = d.var(0, ddof=1) / len(d) + 1e-12
            chi2 += np.sum(mean ** 2 / var); dof += 2
            shift.append(max(np.sum(mean ** 2) - var.sum(), 0) ** .5)      # noise bias removed
    if not dof:
        return np.zeros(2, np.float32)
    return np.array([np.log10(chi2 / dof + .1), np.log10(np.median(shift) / max(depth, 1e-5) + .01) + 1], np.float32)
