"""Validate and order EB2 observation records."""

import numpy as np


def quantiles(data):
    if len(data) == 0:
        return None
    return list(map(float, np.percentile(data, [0, 50, 95, 100])))


def read(paths):
    a = np.vstack([np.loadtxt(p, ndmin=2) for p in sorted(paths)])
    if not np.isfinite(a).all() or len(np.unique(a[:, :3], axis=0)) != len(a):
        raise ValueError("Invalid or duplicate observations")
    return a[np.lexsort(a[:, 2::-1].T)]
