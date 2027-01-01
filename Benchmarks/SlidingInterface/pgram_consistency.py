"""Replay V25 second moments and stationary paired transmission separately."""

import json
from pathlib import Path
import sys

import numpy as np

from .pgram_attribution import responses
from .pgram_eb import _load_difference, stokes
from .pgram_open import ENDS, PACKET_STEPS, _read, _turn, _window
from .run import _sha256


def _stokes_pair(root, tag):
    runs = []
    wall = []
    for folder in (root / "old", root):
        path = folder / "stokes" / tag / "run.log"
        data = stokes(path)
        wall.append(
            [
                line.split()[:-1] if line.startswith("PG_EB_WALL ") else line.split()
                for line in path.read_text().splitlines()
                if line.startswith(("PG_EB_WALL ", "PG_STOKES ", "PG_EB_BALANCE "))
            ]
        )
        late = data["windows"][2:]
        data["late_error"] = sum(
            abs(x["torque"] - x["reference_torque"]) for x in late
        ) / sum(abs(x["reference_torque"]) for x in late)
        data["late_gap_peak"] = max(abs(x["centroid_balance"]) for x in late)
        data["late_gap"] = sum(
            abs(x["centroid_balance"] * x["reference_torque"]) for x in late
        ) / sum(abs(x["reference_torque"]) for x in late)
        runs.append(data)
    if wall[0] != wall[1] or any(
        runs[0][k] != runs[1][k]
        for k in ("diameter", "subdivisions", "length", "tau", "re")
    ):
        raise ValueError(f"Unmatched torque controls: {tag}")
    return runs


def _geometry(before, after):
    for index, (a, b) in enumerate(zip(before[:3], after[:3])):
        if index == 2:
            a, b = a[:, :-1], b[:, :-1]
        if not np.array_equal(a, b):
            raise ValueError("Geometry change affected flow or forces")
    if before[3]["package"][1:] != after[3]["package"][1:]:
        raise ValueError("Changed sphere geometry counts")
    if not np.array_equal(before[4][:, :5], after[4][:, :5]):
        raise ValueError("Geometry change affected grid angular balance")


def _first_turn(short, long):
    for a, b in zip(short[:3], long[:3]):
        if not np.array_equal(a, b[: len(a)]):
            raise ValueError("Inconsistent first turn in extended run")


def _packets(read):
    fields = {}
    seed = None
    for name, key, mode in (
        ("A", "A2", None),
        ("B", "B2", None),
        ("T", "B2", "trace"),
        ("F", "B2", "fragment"),
    ):
        series = []
        for group, shear in (("vortex", 0), ("plus", 1), ("minus", -1)):
            tag = f"{mode}_{group}" if mode else group
            audit = read(tag, key, 2, PACKET_STEPS, mode)[3]
            if seed is None:
                seed = audit["seed"]
            if audit["shear"] != shear or not np.allclose(
                seed, audit["seed"], rtol=1e-13, atol=0
            ):
                raise ValueError("Unmatched vortex inputs")
            series.append(audit["section"][1:])
        fields[name] = responses(*series)
    result = {}
    for signal, index, label in (
        ("vortex", 0, "uz"),
        ("odd", 1, "jx_odd"),
        ("odd", 2, "Kxy_odd"),
    ):
        v = {k: x[signal][:, :, index] for k, x in fields.items()}
        scale = np.linalg.norm(v["A"], axis=0)
        if not (scale > 0).all():
            raise ValueError("Missing single-domain reference signal")
        result[label] = {
            i + "-" + j: (np.linalg.norm(v[i] - v[j], axis=0) / scale).tolist()
            for i, j in ("BA", "TA", "FA", "BT", "TF")
        }
        result[label]["A_rms"] = (scale / np.sqrt(PACKET_STEPS)).tolist()
    return result


def _turns(single, candidate):
    report = []
    for start, end in zip((0, *ENDS[:-1]), ENDS):
        if end >= len(candidate[1]):
            break
        b = _turn(candidate[2], start, end)
        net = candidate[4]
        edges = net[np.isin(net[:, 0], (start, end))]
        delta = edges[1] - edges[0]
        row = dict(
            mean_torque=float(b[-1, -1] / (end - start)),
            angular_grid_gap=float(delta[4]),
            angular_hit_gap=float(delta[5]),
        )
        report.append(row)
        if end >= len(single[1]):
            # Only the archived refined reference stops after the first turn.
            continue
        a = _turn(single[2], start, end)
        if not np.array_equal(a[:, 0], b[:, 0]):
            raise ValueError("Unmatched impulse ticks")
        tail = slice(end - 2047, end + 1)
        row.update(
            downstream_std=float(np.std(candidate[1][tail, 0] - single[1][tail, 0])),
            loads=_load_difference(a, b),
        )
    return report


def analyze(root):
    audit = {}
    identities = {}

    def read(group, key, sub, n, mode=None):
        tag = group + "/" + key
        path = root / tag / "run.log"
        control = "packet" if n == PACKET_STEPS else ("eb4" if sub == 4 else None)
        result = _read(key, path, control, fixed_transport=mode)
        metrics, p, _, info, _ = result
        if len(p) != n + 1:
            raise ValueError(f"Wrong run length: {tag}")
        window = _window(metrics, 0, n)
        pack = info["package"][0]
        if (
            not window["passed"]
            or identities.setdefault((group.startswith("old/"), sub), pack) != pack
        ):
            raise ValueError(f"Unstable flow or mismatched package: {tag}")
        audit[tag] = dict(
            sha256=_sha256(path), package=pack, core=info["core_residual"], **window
        )
        return result

    turns = {}
    for sub in (2, 4):
        ref = read(f"single{sub}", "A2", sub, ENDS[-1])
        short = read(f"geom{sub}", "A2", sub, ENDS[0])
        _first_turn(short, ref)
        old_ref = (
            read("old/three", "A2", sub, ENDS[-1])
            if sub == 2
            else read("old/eb4", "A2", sub, ENDS[0])
        )
        _geometry(old_ref, ref if sub == 2 else short)
        turns[f"old{sub}/A2"] = _turns(old_ref, old_ref)
        turns[f"geom{sub}/A2"] = _turns(ref, ref)
        for key in ("B2", "C2"):
            old = read("old/three" if sub == 2 else "old/refined", key, sub, ENDS[-1])
            new = read(f"geom{sub}", key, sub, ENDS[-1])
            _geometry(old, new)
            turns[f"old{sub}/{key}"] = _turns(old_ref, old)
            turns[f"geom{sub}/{key}"] = _turns(ref, new)
        fixed = read(
            "fragment2" if sub == 2 else "long4", "B2", sub, ENDS[-1], "fragment"
        )
        turns[f"fragment{sub}"] = _turns(ref, fixed)
        if sub == 4:
            _first_turn(read("fragment4", "B2", sub, ENDS[0], "fragment"), fixed)
        else:
            turns["trace2"] = _turns(ref, read("trace2", "B2", sub, ENDS[0], "trace"))
    if len(set(identities.values())) != 4:
        raise ValueError("Expected distinct V25 packages")
    return dict(
        audit=audit,
        turns=turns,
        packets=_packets(read),
        stokes={
            k: _stokes_pair(root, k)
            for k in ("c12", "a24", "b24", "c24", "a48", "q24", "s24", "v24")
        },
    )


if __name__ == "__main__":
    print(json.dumps(analyze(Path(sys.argv[1])), indent=2, allow_nan=False))
