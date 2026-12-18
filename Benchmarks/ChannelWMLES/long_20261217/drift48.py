"""Separate window-mean spatial contributions from instantaneous momentum changes."""

import numpy as np
import json
import sys
from channel_production import stats

scale = stats.BULK_PLUS * stats.FRICTION
records = {}
previous = None
for end in range(130, int(sys.argv[1]) + 1, 10):
    with np.load(f"h{end}.npz") as d:
        profile = d["means"][:, :, 0].mean(axis=0)
        momentum = d["planes"][:, :, 0].mean(axis=1)
        impulse = d["walls"][:, :2].mean(axis=1)
    if previous is not None:
        delta = (profile - previous) * 100 / scale
        idx = np.minimum(np.arange(96), np.arange(95, -1, -1))
        predicted = 2400 / 48 * (stats.DRIVE - impulse)
        records[end] = dict(
            change_pp=delta.mean(),
            inner6_pp=delta[idx < 6].sum() / 96,
            middle_pp=delta[(idx >= 6) & (idx < 24)].sum() / 96,
            outer_pp=delta[idx >= 24].sum() / 96,
            momentum_change=momentum[-1] - momentum[0],
            predicted=predicted.sum(),
            max_residual=max(abs(np.diff(momentum) - predicted)),
        )
    previous = profile
print(json.dumps(records, indent=2))
