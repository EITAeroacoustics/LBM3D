"""Apply the existing common-weight bounds to complete new production intervals."""

import json
import sys
from pathlib import Path
import numpy as np
from channel_high_re_bounds import bounds, DNS
from channel_production import stats


def check(case, end, width):
    rows = json.loads(Path(f"{case}/through{end}.json").read_text())[
        "windows" if width == 10 else "blocks"
    ]
    m, w = [], []
    for t in range(190, end + 1, 10):
        with np.load(f"{case}/t{t}.npz") as f:
            m.extend(f["means"].reshape(-1, 5 * width, 70, 16).mean(axis=1))
            w.extend(f["walls"].reshape(-1, 5 * width, 4).mean(axis=1))
    m = np.array(m)
    wall = np.array(w)[:, :2] / stats.DRIVE
    bulk = m[:, :, 0].mean(axis=1) / (DNS.bulk_plus * stats.FRICTION)
    tau = wall.mean(axis=1)
    for key, series in (("bulk_error", bulk - 1), ("cf_error", tau / bulk**2 - 1)):
        np.testing.assert_allclose(series, [r[key] for r in rows], rtol=0, atol=1e-12)

    def sides(key):
        return np.array([[r["low_" + key], r["high_" + key]] for r in rows])

    s = np.stack((m[:, 3:18], m[:, 66:51:-1]), axis=1) / stats.FRICTION
    result = bounds(bulk, tau, s[..., 0], s[..., 1], sides("u"), sides("shear"))
    result["side_cf_min"] = (wall.min(axis=0) / bulk.max() ** 2 - 1).tolist()
    result["side_cf_max"] = (wall.max(axis=0) / bulk.min() ** 2 - 1).tolist()
    result["balance"] = max(abs(r[k]) for r in rows for k in ("balance", "balance_z"))
    return result


end = int(sys.argv[1])
data = {
    case: {str(width): check(case, end, width) for width in (10, 2)}
    for case in ("long", "reverse")
}
Path(f"weights{end}.json").write_text(
    json.dumps(data, indent=2, allow_nan=False) + "\n"
)
