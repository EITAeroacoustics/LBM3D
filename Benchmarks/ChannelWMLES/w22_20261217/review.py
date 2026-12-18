"""Run from w21long with the original production analysis environment."""

import json
from pathlib import Path
import numpy as np
from assess import config, p
from jackknife import metrics


def review(group):
    half = 48 if group == "h48" else 35
    _, _, layer, ref, table = config(half)
    if half == 48:
        files = ["../w21h/formal"] + [f"h{i}" for i in range(130, 171, 10)]
        summary = "through170"
    else:
        files = [f"{group}/t{i}" for i in range(190, 281, 10)]
        summary = f"{group}/through280"
    means, walls = [], []
    for file in files:
        with np.load(file + ".npz") as data:
            assert data["means"].shape == (50, 2 * half, 16)
            means.append(data["means"])
            walls.append(data["walls"])
    raw = np.concatenate(means)
    actual = metrics(raw, np.concatenate(walls), layer, ref, table)
    blocks = json.loads(Path(summary + "_jackknife.json").read_text())
    full = blocks.pop("full")
    margins = {}
    for key, value in actual.items():
        np.testing.assert_allclose(value, full[key], rtol=0, atol=1e-12)
        limit = 0.05 if key == "bulk" or key.endswith("_u") else 0.10
        margins[key] = 100 * (
            limit - abs(value) - max(b["half95"][key] for b in blocks.values())
        )
    result = dict(margin_pp=margins)
    for side, sign in (("low", 1), ("high", -1)):
        rows = p.stress.side(
            raw.mean(axis=0)[:, :12],
            table,
            layer,
            sign,
            bulk_plus=ref.bulk_plus,
            name=ref.name,
        )["rows"]
        result[side] = rows
        print(
            group, side, [round(rows[i]["delta_u_plus"], 4) for i in (0, layer - 1, -1)]
        )
    if half == 35:
        modes = [
            json.loads(Path(f"pair{i}.json").read_text())[group]["modes"]
            for i in range(190, 281, 10)
        ]
        result["peak_percent"] = {
            key: 100 * max(max(m[key]["fraction"]) for m in modes) for key in modes[0]
        }
        print(
            {
                var: max(
                    v for k, v in result["peak_percent"].items() if "_" + var + "_" in k
                )
                for var in ("rho", "u", "w")
            }
        )
    print(min(margins.items(), key=lambda item: item[1]))
    return result


if __name__ == "__main__":
    Path(__file__).with_name("profiles.json").write_text(
        json.dumps(
            {group: review(group) for group in ("h48", "long", "reverse")},
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
