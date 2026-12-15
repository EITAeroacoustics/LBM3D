"""D48 wall shear work and receiver kinetic energy on the verified 5.4 trajectory."""

import json
import math
from pathlib import Path
import tempfile

import numpy as np

import wall_d48 as d48
import wall_receiver as receiver
from wall_receiver_plan import ReceiverPlan, VELOCITY, check, replay, trace

FIELDS = """fine facets limited target reflection request applied withheld
applied_pos applied_neg withheld_abs receivers old base corrected decoded
direct spin gain loss spin_gain spin_loss direct_work spin_work round round_abs
dm max_error""".split()
COUNTS = {"fine", "facets", "limited", "receivers"}
WINDOWS = ((1, 16), (1, 48), (1, 80), (51, 76))


def parse(line):
    row = {}
    for field in line.split()[1:]:
        k, val = field.split("=")
        check(k not in row, f"Repeated energy key {k}")
        row[k] = int(val) if k in COUNTS else float(val)
    check(
        row.keys() == set(FIELDS) and all(map(math.isfinite, row.values())),
        "Incomplete or nonfinite energy record",
    )
    return row


def validate(r, previous):
    n = r["fine"]
    check(
        r["target"] <= 0
        and 0 <= r["max_error"] < 1e-14
        and abs(r["dm"]) < 1e-10 * d48.H**3,
        f"Target work, mass or local identity at {n}",
    )
    for k in (
        "applied_pos",
        "gain",
        "spin_gain",
        "round_abs",
        "withheld_abs",
        "old",
        "base",
        "corrected",
        "decoded",
    ):
        check(r[k] >= 0, f"Bad sign for {k} at {n}")
    for k in ("applied_neg", "loss", "spin_loss"):
        check(r[k] <= 0, f"Bad sign for {k} at {n}")
    for k in ("round", "withheld"):
        check(abs(r[k]) <= r[k + "_abs"] + 1e-14, f"Invalid L1 sum for {k} at {n}")
    if previous is not None:
        check(
            receiver.close(previous["decoded"], r["old"]), f"Broken AA sequence at {n}"
        )
    for name, terms in (
        ("target", ("reflection", "request")),
        ("target", ("applied", "withheld")),
        ("applied", ("applied_pos", "applied_neg")),
        ("direct", ("direct_work",)),
        ("spin", ("spin_work",)),
        ("spin", ("spin_gain", "spin_loss")),
        ("corrected", ("base", "direct", "spin")),
        ("decoded", ("corrected", "round")),
    ):
        check(
            receiver.close(r[name], math.fsum(r[k] for k in terms)),
            f"Energy identity for {name} at {n}",
        )
    check(
        receiver.close(r["direct"] + r["spin"], r["gain"] + r["loss"]),
        f"Feedback identity at {n}",
    )


def summary(rows):
    total = {
        k: math.fsum(r[k] for r in rows)
        for k in FIELDS
        if k not in COUNTS | {"old", "base", "corrected", "decoded", "max_error"}
    }
    other = math.fsum(r["base"] - r["old"] for r in rows)
    change = rows[-1]["decoded"] - rows[0]["old"]
    feedback = total["direct"] + total["spin"]
    check(
        receiver.close(change, other + feedback + total["round"]),
        "Open receiver ledger",
    )
    return dict(
        **total,
        pre_feedback=other,
        feedback=feedback,
        change=change,
        max_error=max(r["max_error"] for r in rows),
        max_abs_dm=max(abs(r["dm"]) for r in rows),
        steps_with_gain=sum(r["direct"] + r["spin"] > 0 for r in rows),
    )


def history(text, name, ranks):
    peaks = receiver.check_history(text, name, ranks)
    rows = [
        parse(line) for line in text.splitlines() if line.startswith("WALL_ENERGY ")
    ]
    ref = receiver.table(receiver.WINDOW / name / "fine.csv")
    count = json.loads((receiver.WINDOW / "results.json").read_text())[name][
        "receiver_count"
    ]
    for i, (r, saved) in enumerate(zip(rows, ref, strict=True)):
        check(
            r["fine"] == i + 1
            and r["facets"] == int(saved["groups"])
            and r["limited"] == int(saved["limited"])
            and r["receivers"] == count,
            f"Missing step, root or receiver in {name} at {i + 1}",
        )
        validate(r, rows[i - 1] if i else None)
    result = dict(
        ranks=ranks,
        facets=rows[0]["facets"],
        receivers=count,
        mach_target_met=all(p["maximum"] < 0.3 for p in peaks),
        over=sum(int(p["over"]) for p in peaks),
        windows={f"{a}-{b}": summary(rows[a - 1 : b]) for a, b in WINDOWS},
    )
    return rows, result


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def state(mass):
    m = mass.sum(axis=1)
    check(np.isfinite(mass).all() and np.all(m > 0), "Invalid receiver mass")
    p = mass @ VELOCITY
    u = p / m[:, None]
    return m, p, u, 0.5 * dot(p, u)


def increment(a, b):
    # Include the mass term even at an EB2 cell with tiny fluid volume.
    work = 0.5 * (dot(a[2] + b[2], b[1] - a[1]) - dot(a[2], b[2]) * (b[0] - a[0]))
    change = b[3] - a[3]
    check(np.allclose(work, change, rtol=1e-11, atol=1e-14), "Kinetic identity")
    return change


def budget(base, direct, couple, own, corrected, decoded):
    a, b, c, d = map(state, (base, base + direct, corrected, decoded))
    # Use a common midpoint, avoiding order-dependent attribution of mixed terms.
    midpoint = 0.5 * (b[2] + c[2])
    local = dot(midpoint, own @ VELOCITY)
    other = dot(midpoint, (couple - own) @ VELOCITY)
    for term in (own, couple - own):
        check(np.all(np.abs(term.sum(axis=1)) < 1e-14), "Spin changed receiver mass")
    # At zero midpoint velocity, work alone cannot reveal a missing impulse.
    check(
        np.allclose(b[1] + couple @ VELOCITY, c[1], rtol=1e-11, atol=1e-14),
        "Unclosed spin impulse",
    )
    spin = increment(b, c)
    residual = np.abs(spin - local - other)
    check(np.all(residual < 1e-14), "Unclosed spin transfer")
    return dict(
        base=a[3],
        direct=increment(a, b),
        local=local,
        neighbor=other,
        spin=spin,
        feedback=increment(a, c),
        rounding=increment(c, d),
        decoded=d[3],
        error=residual,
    )


def paired(folder, name, ranks, keys):
    cells = receiver.read_cells(receiver.REFERENCE / "cells.txt")
    plan = ReceiverPlan(folder, ranks, cells)
    reference = json.loads((receiver.REFERENCE / "results.json").read_text())
    check(
        plan.summary == reference["plan"]
        and receiver.read_cells(folder / "receiver.cells") == cells
        and receiver.read_cells(folder / "receiver.groups") == plan.groups
        and tuple(map(int, (folder / "receiver.steps").read_text().split()))
        == receiver.STEPS,
        "Different receiver dependencies",
    )
    volume = np.array([plan.volume[c] for c in cells])
    expected = {
        tuple(int(v[k]) for k in ("fine", "i", "j", "k")): v
        for v in receiver.table(receiver.REFERENCE / f"{name}.csv")
    }
    result = {}
    for step, roots, pops, projection in trace(folder, ranks, plan, receiver.STEPS):
        raw = dot(projection, roots[plan.group, 2:])
        direct, couple, own = plan.apply(raw * roots[plan.group, 1], split=True)
        base, _, corrected, observed = pops.transpose(2, 0, 1)
        fields = budget(
            base, direct, couple, own, corrected, observed * volume[:, None]
        )
        # The original 19-direction audit also validates factors, positivity
        # and the sparse caps. A matching kinetic energy alone is insufficient.
        for i, row in enumerate(replay(plan, step, roots, pops, projection)):
            cell = cells[i]
            key = (step, *cell)
            v = expected[key]
            kinetic = float(v["rho"]) * volume[i] * float(v["ma"]) ** 2 / 6
            check(
                receiver.close(fields["decoded"][i], kinetic)
                and all(receiver.close(x, float(v[k])) for k, x in row.items()),
                "Changed 5.4 receiver state",
            )
            if key in keys:
                result[key] = {k: float(v[i]) for k, v in fields.items()}
    check(result.keys() == keys, "Missing paired receiver")
    return result


def compare_partition(folder, output, rows, pairs):
    text = (folder / "trace.log").read_text()
    control, _ = history(text, "far", 2)
    events = receiver.locate(folder, 2, list(d48.records(text, "WALL_RECEIVER_MACH")))
    check(events.keys() == pairs.keys(), "Partition changed crossing locations")
    hot = paired(folder, "far", 2, pairs.keys())
    delta = {}
    for a, b in zip(rows, control, strict=True):
        for k in FIELDS:
            check(receiver.close(a[k], b[k]), f"Partition changed {k} at {a['fine']}")
            delta[k] = max(delta.get(k, 0), abs(a[k] - b[k]))
    error = 0.0
    for key, a in pairs.items():
        for k, x in a.items():
            check(receiver.close(x, hot[key][k]), f"Partition changed {k} at {key}")
            error = max(error, abs(x - hot[key][k]))
    d48.dump_rows(output / "far_r2.csv", control)
    comparison = dict(max_abs_by_field=delta, max_abs_paired=error)
    (output / "partition.json").write_text(json.dumps(comparison, indent=2) + "\n")


def analyze(root, output, *, partition=False):
    result = {}
    pairs = {}
    keys = {
        tuple(int(row[k]) for k in ("fine", "i", "j", "k"))
        for row in receiver.table(receiver.REFERENCE / "far.csv")
        if float(row["ma"]) >= 0.3
    }
    for name, ranks in receiver.RANKS.items():
        folder = root / name
        # An earlier sparse recording may be reused only after matching both
        # sets of 80 AA digests, loads, Ma and limiter history to the same run.
        text = (folder / "trace.log").read_text()
        if (folder / "energy.log").exists():
            receiver.check_history(text, name, ranks)
            text = (folder / "energy.log").read_text()
        rows, result[name] = history(text, name, ranks)
        d48.dump_rows(output / f"{name}.csv", rows)
        if name == "far":
            peaks = list(d48.records(text, "WALL_RECEIVER_MACH"))
            check(
                receiver.locate(folder, ranks, peaks).keys() == keys,
                "Changed event set",
            )
        pairs[name] = data = paired(folder, name, ranks, keys)
        if name == "far" and partition:
            compare_partition(root / "check", output, rows, data)
        result[name]["paired"] = {
            "count": len(data),
            "sum": {
                k: math.fsum(row[k] for row in data.values())
                for k in next(iter(data.values()))
                if k != "error"
            },
            "positive": {
                k: sum(row[k] > 0 for row in data.values())
                for k in ("direct", "local", "neighbor", "spin", "feedback")
            },
            "max_error": max(row["error"] for row in data.values()),
        }
    table = []
    for key in sorted(keys):
        row = dict(zip(("fine", "i", "j", "k"), key))
        for name, data in pairs.items():
            row.update({f"{name}_{k}": v for k, v in data[key].items()})
        table.append(row)
    d48.dump_rows(output / "hotspots.csv", table)
    (output / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    return result


def main():
    args = receiver.arguments(__doc__, partition=True)
    if args.replay:
        result = analyze(args.replay, args.output, partition=args.check_partition)
    else:
        with tempfile.TemporaryDirectory(dir=args.output) as tmp:
            root = Path(tmp)
            times = {
                k: receiver.generate(args, root, k, n, energy=True)
                for k, n in receiver.RANKS.items()
            }
            if args.check_partition:
                work = root / "check"
                work.mkdir()
                for name in ("package", "pre.inputs", "layout.txt", "body.stl"):
                    (work / name).symlink_to(root / "far" / name)
                times["check"] = receiver.record(args, work, "far", 2, 0.0, energy=True)
            (args.output / "timing.json").write_text(json.dumps(times, indent=2) + "\n")
            result = analyze(root, args.output, partition=args.check_partition)
    d48.check_mach(result)


if __name__ == "__main__":
    main()
