"""Matched D24 diagnostics. No control below changes the accepted solver."""

import argparse
import json
from pathlib import Path

import numpy as np

from .pgram_eb import _load_difference
from .pgram_open import ENDS, _arm_budget, _read, _window
from .run import _sha256


def split_torque(raw, actual, shift, rotated):
    """Raw IBM replays omit the wall term. Restore it once per physical step."""
    t, static, native, second = raw.T
    if not np.array_equal(t, actual[:, 0]):
        raise ValueError("Torque clocks differ")
    static = static + shift * t
    wall = 0.0 if rotated else shift * t
    native = native + wall
    second = second + wall
    if not rotated and not np.array_equal(static, native):
        raise ValueError("Changing frame at zero angular velocity")
    if (
        max(
            abs(actual[1, -1] - native[1]),
            abs(static[1] - shift),
            abs(second[1] - native[1]),
        )
        > 1e-10
        or raw[0].any()
    ):
        raise ValueError("Inconsistent uniform start")
    return np.column_stack(
        (static, native - static, second - native, actual[:, -1] - second)
    )


def torque(data):
    reference = data["budget/B2"][3]["wall_shift"]
    parts = {}
    for k in "BC":
        _, p, loads, audit, _ = data["budget/" + k + "2"]
        _, old_p, old_l, old_audit, _ = data["three/" + k + "2"]
        if not (
            np.array_equal(p, old_p)
            and np.array_equal(loads, old_l)
            and audit["package"] == old_audit["package"]
        ):
            raise ValueError("Instrumented flow changed")
        parts[k] = split_torque(audit["budget"], loads, reference, k == "C")
    clocks = data["budget/B2"][2][:, 0]
    edges = np.searchsorted(clocks, [0, *ENDS])
    result = {}
    for k, array in [*parts.items(), ("C-B", parts["C"] - parts["B"])]:
        impulses = np.diff(array[edges], axis=0)
        result[k] = [
            dict(static=s, frame=f, second=q, remaining=h, total=s + f + q + h)
            for s, f, q, h in impulses.tolist()
        ]
    diff = parts["C"] - parts["B"]
    mean = np.diff(diff[edges], axis=0) / np.diff(clocks[edges])[:, None]
    result["mean_change_C-B"] = np.diff(mean, axis=0).tolist()
    result["window"] = []
    for start, end in zip(edges, edges[1:]):
        a, b = map(int, clocks[[start, end]])
        rows = slice(start, end + 1)
        loads = {k: data["three/" + k + "2"][2][rows] for k in "ABC"}
        delta = _load_difference(loads["B"], loads["C"])["axial_torque"]
        arms = [
            _arm_budget(data["budget/" + k + "2"][3]["torque_terms"], a, b)
            for k in "BC"
        ]
        result["window"].append(
            dict(
                steps=[a, b],
                mean={
                    k: float((v[-1, -1] - v[0, -1]) / (b - a)) for k, v in loads.items()
                },
                relative_l1=delta["relative_l1"],
                signed=delta["mean_load_delta"],
                arm_difference={
                    key: float(arms[1][key] - arms[0][key]) for key in arms[0]
                },
            )
        )
    return result


def order_report(pressure, start=0):
    """Hann RMS in the same order band and phase locked to the absolute spin."""
    t = np.arange(1, len(pressure) + 1) + start
    w = np.hanning(len(t))
    signal = (pressure - pressure.mean()) * w
    bins = np.fft.rfft(signal) * np.sqrt(2 / (len(t) * np.dot(w, w)))
    band = abs(bins[120:360])
    lines = {}
    for m in (120, 124, 144, 160, 240, 280, 288, 324):
        z = np.sqrt(2) * np.dot(np.exp(-1j * m * 0.001 * t), signal) / w.sum()
        lines[str(m)] = dict(
            rms=float(np.linalg.norm(bins[m - 1 : m + 2])),
            locked=[float(z.real), float(z.imag)],
        )
    return dict(
        peak=120 + int(band.argmax()), band_rms=float(np.linalg.norm(band)), lines=lines
    )


def wall_grid(data):
    """Resolve the wall quadrature effect separately at fixed flow resolution."""
    result = {}
    for group in ("three", "refined"):
        for k in "ABC":
            label = group + "/" + k + "2"
            if group == "refined" and k == "A":
                label = "eb4/A2"
            _, p, f, audit, _ = data[label]
            if group == "refined" and k != "A":
                _, old_p, old_f, _, _ = data["eb4/" + k + "2"]
                if not np.array_equal(p[: len(old_p)], old_p) or not np.array_equal(
                    f[: len(old_f)], old_f
                ):
                    raise ValueError("Different EB4 prefix")
            result[label] = []
            for start, end in zip((0, *ENDS), ENDS):
                if end >= len(p):
                    break
                terms = _arm_budget(audit["torque_terms"], start, end)
                result[label].append(
                    {name: float(v / (end - start)) for name, v in terms.items()}
                )
    return result


def pressure_grid(data):
    n = ENDS[0]
    signals = {}
    stats = {}
    for group in ("three", "sectors144", "eb4", "eb4_144"):
        for letter in "ABC" if group in ("three", "eb4") else "BC":
            label = group + "/" + letter + "2"
            _, p, loads, _, _ = data[label]
            upstream = p[1 : n + 1, 1]
            signals[label] = upstream
            stats[label] = dict(
                order_report(upstream),
                mean_torque=float(loads[loads[:, 0] == n, -1].item() / n),
            )
    rotation = {}
    for group in ("three", "sectors144", "eb4", "eb4_144"):
        rotation[group] = order_report(signals[group + "/C2"] - signals[group + "/B2"])
    repeats = {}
    for label in ("three/A2", "three/B2", "three/C2", "refined/B2", "refined/C2"):
        p = data[label][1]
        turns = [order_report(p[a + 1 : b + 1, 1], a) for a, b in zip((0, *ENDS), ENDS)]
        repeats[label] = dict(peak=[row["peak"] for row in turns])
        for m in turns[0]["lines"]:
            z = np.asarray([row["lines"][m]["locked"] for row in turns])
            amplitude = np.linalg.norm(z, axis=1)
            repeats[label][m] = dict(
                amplitude=amplitude.tolist(),
                phase_deg=np.degrees(np.arctan2(z[:, 1], z[:, 0])).tolist(),
                resultant=float(np.linalg.norm(z.sum(axis=0)) / amplitude.sum())
                if amplitude.sum()
                else None,
            )
    return dict(cases=stats, rotation_difference=rotation, three_turns=repeats)


def responses(zero, plus, minus):
    return dict(vortex=zero, odd=(plus - minus) / 2, even=(plus + minus) / 2 - zero)


def packet_report(data):
    cases = {}
    for letter in "AGBC":
        keys = (
            ["direct" + s + "/B2" for s in ("0", "p", "m")]
            if letter == "G"
            else [g + "/" + letter + "2" for g in ("vortex", "plus", "minus")]
        )
        traces = [data[k][3] for k in keys]
        ref = data["vortex/A2"][3]["seed"]
        if [a["shear"] for a in traces] != [0, 1, -1] or any(
            not np.allclose(a["seed"], ref, atol=0, rtol=1.0e-13) for a in traces
        ):
            raise ValueError("Inconsistent packet initialization")
        cases[letter] = responses(*(a["section"][1:] for a in traces))
    result = {}
    for name in cases["A"]:
        values = {k: v[name] for k, v in cases.items()}
        for right, left in ("GA", "BG", "CB", "BA", "CA"):
            values[right + "-" + left] = values[right] - values[left]
        result[name] = {}
        for key, a in values.items():
            result[name][key] = dict(
                rms=np.sqrt(np.mean(a * a, axis=0)).tolist(),
                max_abs=np.max(abs(a), axis=0).tolist(),
                peak_step=(1 + np.argmax(abs(a), axis=0)).tolist(),
            )
    return dict(
        seed=ref,
        y=[20.5, 24.5, 28.5],
        fields=["uz", "jx", "Kxy", "pressure"],
        responses=result,
    )


def wake_report(data):
    """Fixed, fragment-wise transport with the same spinning sphere."""
    n = ENDS[0]
    pressure = {}
    loads = {}
    for k in "AGBC":
        label = "wake/B2" if k == "G" else "three/" + k + "2"
        _, p, force, _, _ = data[label]
        pressure[k] = p[1 : n + 1, :]
        loads[k] = force[force[:, 0] <= n]
    result = {}
    for pair in ("GA", "BG", "BA", "CB", "CA"):
        y, x = pair
        delta = pressure[y] - pressure[x]
        result[y + "-" + x] = dict(
            loads=_load_difference(loads[x], loads[y]),
            sigma=delta.std(axis=0).tolist(),
            tail_sigma=delta[-2048:].std(axis=0).tolist(),
            tail_mean=delta[-2048:].mean(axis=0).tolist(),
        )
    return dict(
        difference=result,
        tail_sigma={k: p[-2048:].std(axis=0).tolist() for k, p in pressure.items()},
        mean_torque={k: float(v[-1, -1] / n) for k, v in loads.items()},
    )


def analyze(root):
    inputs = {}
    audit = {}
    for group, letters, control in (
        ("three", "ABC", None),
        ("sectors144", "BC", "sectors144"),
        ("budget", "BC", "budget"),
        ("wake", "B", "wake"),
        ("eb4", "ABC", "eb4"),
        ("refined", "BC", "eb4"),
        ("eb4_144", "BC", "eb4_144"),
        *((tag, "ABC", "packet") for tag in ("vortex", "plus", "minus")),
        *((tag, "B", "direct") for tag in ("direct0", "directp", "directm")),
    ):
        for letter in letters:
            key = letter + "2"
            tag = group + "/" + key
            path = root / tag / "run.log"
            inputs[tag] = _read(
                key,
                path,
                control,
                torque_terms=group in ("three", "budget", "eb4", "refined"),
            )
            m, p, _, a, _ = inputs[tag]
            end = len(p) - 1
            if control not in ("packet", "direct") and end != (
                ENDS[-1] if group in ("three", "budget", "refined") else ENDS[0]
            ):
                raise ValueError(f"Unexpected duration {tag}")
            info = _window(m, 0, end)
            if not info["passed"]:
                raise ValueError(f"Invalid flow in {tag}: {info}")
            audit[tag] = dict(
                sha256=_sha256(path),
                package=a["package"][0],
                core=a["core_residual"],
                **info,
            )
    n2 = audit["three/A2"]["package"]
    n4 = audit["eb4/A2"]["package"]
    if n2 == n4 or any(
        r["package"] != (n4 if k.startswith(("eb4", "refined")) else n2)
        for k, r in audit.items()
    ):
        raise ValueError("Sphere identity mismatch")
    return dict(
        audit=audit,
        torque=torque(inputs),
        wall=wall_grid(inputs),
        pressure=pressure_grid(inputs),
        wake=wake_report(inputs),
        packet=packet_report(inputs),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(analyze(parser.parse_args().root), indent=2, allow_nan=False))
