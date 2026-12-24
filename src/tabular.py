"""Inputs for the tree models: 30 features, optionally with measured values and views."""
import numpy as np
from pipeline import extract_features


def features(flux, views):
    """The 30 features, with odd/even and secondary measured on the diagnostic views."""
    out = [extract_features(f) for f in flux]
    for d, v in zip(out, views):
        _, odd, even, sec = np.median(v[:, 46:55], axis=1)
        d.update(even_odd_diff=abs(odd - even), secondary_ratio=-sec, secondary_depth=-sec * d['transit_depth'])
    return np.array([list(d.values()) for d in out])


def everything(flux, views, scalars):
    """Features, measured values and the four views averaged to 20 steps each."""
    return np.nan_to_num(np.hstack([features(flux, views), scalars, views[:, :, :100].reshape(len(views), 80, 5).mean(2)]))
