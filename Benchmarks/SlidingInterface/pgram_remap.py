"""Replay matched D24 switches and rotating volume transport studies."""

import json
from pathlib import Path

import numpy as np

from . import pgram
from .pgram_attribution import responses
from .pgram_consistency import _turns
from .pgram_open import ENDS, PACKET_STEPS, _read, _turn, _window
from .run import _sha256

_PHYSICAL = {"s_": "try", "v_": "planes", "a_": "all", "sr_": "all"}


def _method(prefix):
    if prefix == "a_":
        return 3
    return 2 if prefix in _PHYSICAL else prefix != "old_"


def _same_history(left, right):
    end = ENDS[1]
    for i in (0, 1, 2, 4):

        def prefix(x):
            return x[: end + 1] if i == 1 else x[x[:, 0] <= end]

        if not np.array_equal(prefix(left[i]), prefix(right[i])):
            raise ValueError(f"Unmatched first two turns in field {i}")


def _effects(series):
    for first, switched in (("BB", "BF"), ("FF", "FB")):
        _same_history(series[first], series[switched])
    start, end = ENDS[1:]
    loads = {k: _turn(row[2], start, end) for k, row in series.items()}
    times = loads["A"][:, 0]
    if any(not np.array_equal(times, u[:, 0]) for u in loads.values()):
        raise ValueError("Mismatched switch samples")
    dt = np.diff(times)
    impulses = {k: np.diff(u[:, -1]) for k, u in loads.items()}
    ref = impulses["A"]
    scale = float(abs(ref).sum())
    if not scale > 0:
        raise ValueError("Missing reference torque")

    def describe(d):
        rate = d / dt
        mean = d.sum() / dt.sum()
        return dict(
            mean=float(mean),
            normalized_l1=float(abs(d).sum() / scale),
            fluctuation=float(np.sqrt(np.average((rate - mean) ** 2, weights=dt))),
            signed_fraction=float(dt[rate * mean > 0].sum() / dt.sum()),
            first_window=float(rate[0]),
            last_window=float(rate[-1]),
        )

    def contrast(values):
        bb, bf, fb, ff = (values[k] for k in ("BB", "BF", "FB", "FF"))
        return dict(
            history_on_B=fb - bb,
            history_on_F=ff - bf,
            current_after_B=bf - bb,
            current_after_F=ff - fb,
            history=(fb - bb + ff - bf) / 2,
            current=(bf - bb + ff - fb) / 2,
            interaction=ff - fb - bf + bb,
        )

    # Norms are nonlinear. Contrast the four scalar errors separately.
    difference = {k: describe(v - ref) for k, v in impulses.items()}
    return dict(
        denominator=scale,
        first_window_steps=int(dt[0]),
        last_window_steps=int(dt[-1]),
        difference=difference,
        effects={k: describe(v) for k, v in contrast(impulses).items()},
        l1_points=contrast(
            {k: 100 * v["normalized_l1"] for k, v in difference.items()}
        ),
    )


def _read_case(root, tag, key, sub, *, remap=False, packet=False, swept_rings=False):
    name = tag.split("/")[-1]
    control = "packet" if packet else ("eb4" if sub == 4 else None)
    n = PACKET_STEPS if packet else ENDS[-1]
    path = root / tag / key / "run.log"
    r = _read(
        key,
        path,
        control,
        torque_terms=not packet,
        switch_at=ENDS[1] if name in ("bf2", "bf4", "fb2", "fb4") else None,
        fixed_transport="fragment"
        if name in ("fb2", "fb4", "fragment2", "long4")
        else None,
        remap=remap,
        swept_rings=swept_rings,
    )
    if len(r[1]) != n + 1:
        raise ValueError(f"Wrong duration {path}")
    result = _window(r[0], 0, n)
    if not result["passed"]:
        raise ValueError(f"Unstable case {path}")
    info = r[3]
    result.update(
        core=info["core_residual"], sha256=_sha256(path), package=info["package"][0]
    )
    if remap:
        prefix = "sr_" if swept_rings else {1: "p_", 2: "v_", 3: "a_"}[remap]
        _version(info["remap"], prefix)
        if prefix in _PHYSICAL:
            digest = _build(root, _PHYSICAL[prefix], "lbm3d_pgram_eb_flow")
            _trace(path.parent, digest)
            if not info["remap"]["peak"] > 0:
                raise ValueError("No physical prism transfer")
        result["remap"] = info["remap"]
    if not packet:
        start, end = ENDS[1:]
        m = info["torque_terms"]
        source, hit, offset, frame = np.asarray(m[str(end)]) - m[str(start)]
        net = r[4]
        grid_gap, hit_gap = (net[-1] - net[net[:, 0] == start][0])[4:6]
        if abs(hit_gap - grid_gap - (hit + offset - frame)) > 1e-8:
            raise ValueError("Incomplete grid-to-impact angular ledger")
        result["third_impulse"] = dict(
            source=float(source),
            hit_minus_source=float(hit),
            offset=float(offset),
            frame=float(frame),
            hit_minus_grid=float(hit_gap - grid_gap),
        )
    return r, result


def switches(root, sub, rotating=True):
    setups = dict(
        A=(f"prior/single{sub}", "A2"),
        BB=(f"prior/geom{sub}", "B2"),
        FF=("prior/fragment2" if sub == 2 else "prior/long4", "B2"),
        BF=(f"evidence/bf{sub}", "B2"),
        FB=(f"evidence/fb{sub}", "B2"),
        C=(f"prior/geom{sub}", "C2"),
    )
    if rotating:
        setups["R"] = (f"evidence/remap{sub}", "C2")
    data, audit = {}, {}
    for k, (folder, key) in setups.items():
        data[k], audit[k] = _read_case(root, folder, key, sub, remap=k == "R")
    return _compare(data, audit, switches=True)


def _compare(data, audit, *, switches=False):
    if len({r["package"] for r in audit.values()}) != 1:
        raise ValueError("Unmatched packages")
    turns = {k: _turns(data["A"], r) for k, r in data.items()}

    # Combine the three impulse sums, not the three percentages.
    def combined(load):
        result = []
        for start, end in zip((0, *ENDS[:-1]), ENDS):
            x = _turn(load, start, end)
            keep = (x[:, 0] == start) | (x[:, 0] == end) | (x[:, 0] % 128 == 0)
            result.extend(np.diff(x[keep, -1]))
        return np.asarray(result)

    reference = combined(data["A"][2])
    total = {
        k: float(abs(combined(v[2]) - reference).sum() / abs(reference).sum())
        for k, v in data.items()
    }
    signals = {k: r[1][-2048:, 0] for k, r in data.items()}
    pressure = {
        k: dict(
            std=float(np.std(x)), correlation=float(np.corrcoef(x, signals["A"])[0, 1])
        )
        for k, x in signals.items()
    }
    if not switches:
        return dict(turns=turns, combined_l1=total, pressure=pressure, audit=audit)
    third = _effects(data)
    for term in ("source", "hit_minus_source"):
        bb, bf, fb, ff = (
            audit[k]["third_impulse"][term] for k in ("BB", "BF", "FB", "FF")
        )
        dt = ENDS[-1] - ENDS[1]
        third[term] = dict(
            history=(fb - bb + ff - bf) / (2 * dt),
            current=(bf - bb + ff - fb) / (2 * dt),
        )
    for term in ("history", "current"):
        delta = third["source"][term] + third["hit_minus_source"][term]
        if abs(delta - third["effects"][term]["mean"]) > 1e-11:
            raise ValueError("Unmatched third-turn torque components")
    return dict(
        turns=turns,
        combined_l1=total,
        pressure=pressure,
        audit=audit,
        third=third,
    )


def packets(root, *, swept=False, full=False, matched_rings=False):
    fields, audit = {}, {}
    seed = None
    methods = (
        {"A": False, "SR": 2, "F": 3}
        if matched_rings
        else {"A": False, "C": False, "R": True}
    )
    if swept:
        methods["S"] = 2
    if full:
        methods["F"] = 3
    for k, method in methods.items():
        series = []
        for name, shear in (("vortex", 0), ("plus", 1), ("minus", -1)):
            tag = "prior/" + name if k == "A" else f"evidence/{k}_{name}"
            run, audit[k + name] = _read_case(
                root,
                tag,
                "A2" if k == "A" else "C2",
                2,
                remap=method,
                packet=True,
                swept_rings=k == "SR",
            )
            info = run[3]
            if matched_rings and k in ("SR", "F"):
                if info["remap"].get("rings") != pgram.R18_RINGS:
                    raise ValueError("Mismatched packet rings")
            if seed is None:
                seed = info["seed"]
            if info["shear"] != shear or not np.allclose(
                seed, info["seed"], rtol=1e-13, atol=0
            ):
                raise ValueError("Unmatched vortex or stress seeds")
            series.append(info["section"][1:])
        fields[k] = responses(*series)
    if len({row["package"] for row in audit.values()}) != 1:
        raise ValueError("Unmatched packet packages")
    norms = {}
    for name, sig, i in (("uz", "vortex", 0), ("jx", "odd", 1), ("Kxy", "odd", 2)):
        x = {k: v[sig][:, :, i] for k, v in fields.items()}
        scale = np.linalg.norm(x["A"], axis=0)
        if not (scale > 0).all():
            raise ValueError("Missing reference signal")
        norms[name] = {
            k: (np.linalg.norm(x[k] - x["A"], axis=0) / scale).tolist()
            for k in methods
            if k != "A"
        }
    return dict(audit=audit, relative=norms)


def _wave(root, name, sub, tensor, prefix, uniform=0, *, folder=None):
    path = root / "evidence" / "analytic" / (folder or prefix + name) / "run.log"
    data = pgram.measure(
        path,
        sub,
        2,
        2,
        pgram.INCIDENT_PHASE,
        1,
        uniform=uniform,
        tau=0.500144,
        cs=0.16,
        tensor=tensor,
        bgk=True,
        incident=True,
        remap=_method(prefix),
        swept_rings=prefix == "sr_",
    )
    head = data if tensor or uniform else data[0]
    head["sha256"] = _sha256(path)
    if prefix in _PHYSICAL:
        label = _PHYSICAL[prefix]
        if folder and folder.startswith("all_cost_"):
            label = "all"
        if folder and folder.startswith("matched_D"):
            label = "dense"
        _trace(path.parent, _build(root, label))
    if prefix != "old_":
        _version(head["remap"], prefix)
        if not uniform and not head["remap"]["peak"] > 0:
            raise ValueError("No transfer for a nonuniform manufactured field")
    if not tensor:
        times = [
            float(line.split()[1])
            for line in path.read_text().splitlines()
            if line.startswith("PG_SECONDS ")
        ]
        if len(times) != 1 or not 0 < times[0] < np.inf:
            raise ValueError("Invalid elapsed time")
        head["seconds"] = times[0]
    return data


def _version(record, prefix):
    if prefix == "a_":
        pgram.check_allocation(
            record["fragments"],
            record["bytes"],
            record["geometry_bytes"],
            record.get("shared_basis"),
            record.get("state_inbox"),
        )
        return
    if prefix in ("v_", "s_", "sr_"):
        if record["bytes"] < 42 * record["fragments"]:
            raise ValueError("Undersized swept volume workspace")
        return
    size = 20 if not prefix else 44
    # AMReX capacity includes allocation padding. The two layouts have
    # disjoint storage ranges for all grids in this experiment.
    if not 0 <= record["bytes"] - size * record["fragments"] < record["fragments"]:
        raise ValueError("Mismatched volume workspace")


def precision(root, prefix):
    def read(name):
        return [
            _wave(root, name + str(i), i, name == "tensor", prefix) for i in range(1, 4)
        ]

    tensors = read("tensor")
    shear = read("shear")
    if prefix in ("a_", "sr_"):
        rings = [sample["remap"].get("rings") for sample in tensors]
        if (any(rings) and not all(rings)) or rings != [
            grid[0]["remap"].get("rings") for grid in shear
        ]:
            raise ValueError("Mixed end-disk layouts in convergence study")
    tensor = pgram.shear.summarize(tensors)
    windows = [pgram.shear.summarize([grid[j] for grid in shear]) for j in (1, 2)]
    return dict(
        tensor=tensor,
        initial=[grid[0] for grid in shear],
        windows=windows,
        passed=tensor["passed"] and all(w["passed"] for w in windows),
    )


def noise(root, prefix, n=2049):
    if prefix == "sr_":
        raise ValueError("Matched rings are not part of the seeded noise study")
    result = {}
    for case in ("aligned", "half", "rotating"):
        path = root / "evidence" / "analytic" / (prefix + case) / "run.log"
        d = pgram.disturbance(path, case, n, remap=_method(prefix))
        _version(d["remap"], prefix)
        if prefix in _PHYSICAL:
            _trace(path.parent, _build(root, _PHYSICAL[prefix]))
            if not d["remap"]["peak"] > 0:
                raise ValueError("No seeded transfer")
        d["energy_ratio"] = d["final_q"] / d["initial_q"]
        result[case] = d
    return result


def _timing(root, *, swept=False):
    samples = {}
    identity = set()
    allocations = {}
    labels = ("A1", "B1", "C1", "C2", "B2", "A2") if swept else ("A1", "B1", "B2", "A2")
    for tag in labels:
        folder = ("cost_" if swept else "timing_") + tag
        case = root / "evidence" / "analytic" / folder
        log = case / "run.log"
        record = _wave(
            root,
            "shear2",
            2,
            False,
            {"A": "old_", "B": "p_", "C": "v_"}[tag[0]],
            folder=folder,
        )[0]
        checks = (case / "SHA256").read_text().splitlines()
        if (
            len(checks) != 3
            or checks[0].split()[0] != _sha256(case / "command")
            or checks[1].split()[0] != _sha256(log)
        ):
            raise ValueError("Different timing inputs or trace")
        identity.add(((case / "command").read_text().split()[0], checks[2].split()[0]))
        if swept:
            allocations[tag] = dict(
                sha256=record["sha256"],
                remap=record.get("remap"),
                total=record["layout"]["fragments"],
            )
        samples[tag] = record["seconds"]
    if len(identity) != 1:
        raise ValueError("Timing runs require one GPU and one binary")
    gpu, binary = identity.pop()
    return dict(
        gpu=gpu,
        binary=binary,
        seconds=samples,
        **(
            {
                "allocations": allocations,
                "swept_ratio": (samples["C1"] + samples["C2"])
                / (samples["A1"] + samples["A2"]),
            }
            if swept
            else {}
        ),
        ratio=(samples["B1"] + samples["B2"]) / (samples["A1"] + samples["A2"]),
    )


def _trace(case, binary):
    manifest = (case / "SHA256").read_text().splitlines()
    if len(manifest) != 3 or [line.split()[0] for line in manifest] != [
        _sha256(case / "command"),
        _sha256(case / "run.log"),
        binary,
    ]:
        raise ValueError(f"Wrong build or trace {case}")
    return (case / "command").read_text().split()[0]


def _build(root, label, executable="lbm3d_pgram_flow"):
    rows = (root / "evidence" / (label + ".bin")).read_text().splitlines()
    (digest,) = [
        line.split()[0] for line in rows if Path(line.split()[1]).name == executable
    ]
    if len(bytes.fromhex(digest)) != 32:
        raise ValueError("Invalid build identity")
    return digest


def _geometry(log):
    rows = [
        line.split()
        for line in log.read_text().splitlines()
        if line.startswith("PG_SWEEP_")
    ]
    if len(rows) != 11 or rows[0][::2] != ["PG_SWEEP_VOLUME", "oblique"]:
        raise ValueError("Missing sweep geometry")
    total, oblique = map(float, rows[0][1::2])
    h = np.pi / 60
    angles = (
        0.0,
        h / 8,
        h / 2,
        h - 1e-10,
        h,
        h + 1e-10,
        0.327,
        -0.731,
        1.731,
        np.pi / 2,
    )
    phases = []
    for row, angle in zip(rows[1:], angles):
        r = dict(zip(row[::2], map(float, row[1::2]), strict=True))
        if not (
            abs(r["PG_SWEEP_PHASE"] - angle) < 1e-14
            and 0 < oblique < total
            and 0 < r["coverage"] <= 1 + 1e-12
            and abs(r["volume"] / oblique - r["coverage"]) < 1e-12
            and abs(r["volume"] / total - r["fraction"]) < 1e-12
            and r["checks"] > 0
            and r["active"] > 0
            and 0 <= r["moment"] < 1e-11
            and all(
                0 <= r[k] < 1e-12 for k in ("error", "capacity", "weights", "sparse")
            )
        ):
            raise ValueError("Invalid physical prism intersection")
        phases.append(r)
    if (
        max(abs(phases[i]["coverage"] - 1) for i in (0, -1)) >= 1e-12
        or np.ptp([r["coverage"] for r in phases[3:6]]) >= 1e-8
    ):
        raise ValueError("Identity or sector seam mismatch")
    return dict(total=total, oblique=oblique, phases=phases, sha256=_sha256(log))


def _matched(root):
    def fields(log):
        # The periodic flux reduction can change summation order. Validate
        # it with the existing per-run angular ledger and report its spread.
        return [
            line.rsplit(" ", 1)[0] if line.startswith("PG_LAYOUT ") else line
            for line in log.read_text().splitlines()
            if line.startswith("PG_")
            and not line.startswith(
                ("PG_STUDY swept_volume ", "PG_READBACK ", "PG_AUDIT ", "PG_SECONDS ")
            )
        ]

    def ledger(log):
        return np.asarray(
            [
                list(map(float, line.split()[1:]))
                for line in log.read_text().splitlines()
                if line.startswith(("PG_READBACK ", "PG_AUDIT "))
            ]
        )

    ref = root / "evidence" / "analytic" / "v_shear2" / "run.log"
    samples = {}
    cards = set()
    for label in ("D1", "S1", "S2", "D2"):
        name = "matched_" + label
        case = ref.parent.parent / name
        digest = _build(root, "dense" if label[0] == "D" else "planes")
        cards.add(_trace(case, digest))
        record = _wave(root, "shear2", 2, False, "v_", folder=name)[0]
        if fields(case / "run.log") != fields(ref):
            raise ValueError(f"Non-identical sweep measurements {label}")
        samples[label] = dict(
            seconds=record["seconds"],
            sha256=record["sha256"],
            binary=digest,
            ledger_difference=float(
                np.max(np.abs(ledger(case / "run.log") - ledger(ref)))
            ),
            **record["remap"],
        )
    if len(cards) != 1:
        raise ValueError("Expected a single card for matched comparison")

    def duration(method):
        return sum(samples[method + i]["seconds"] for i in ("1", "2"))

    return dict(gpu=cards.pop(), samples=samples, ratio=duration("S") / duration("D"))


def _all_geometry(root, *, rings=False):
    case = root / "evidence" / ("ring_geometry" if rings else "all_geometry")
    _trace(case, _build(root, "all", "lbm3d_pgram_revolution"))
    log = case / "run.log"
    lines = [
        row.split() for row in log.read_text().splitlines() if row.startswith("PG_ALL")
    ]
    counts = [
        tuple(map(int, row.split()[1:]))
        for row in log.read_text().splitlines()
        if row.startswith("PG_RINGS")
    ]
    if counts != ([pgram.R18_RINGS] if rings else []):
        raise ValueError("Wrong end disk geometry")
    fragments = pgram.ring_fragments(counts[0] if rings else ())
    if len(lines) != 10 or lines[-1][:2] != ["PG_ALL_COMPLETE", str(fragments)]:
        raise ValueError("Incomplete all-direction geometry")
    _, _, tiles, pieces = lines[-1]
    pitch = np.pi / 60
    reference = (
        (0, 32760.0708128921),
        (np.pi / 2, 32760.0708128921),
        (1e-9, 32760.07078773),
        (-0.731, 24402.9164940965),
        (pitch / 2, 32168.2500508668),
        (1.731, 29720.0186542892),
        (pitch, 31700.1918302397),
        (-0.001, 32735.0146161552),
        (0.345, 27006.2269486014),
    )
    phases = []
    for row, (angle, volume) in zip(lines[:-1], reference):
        if len(row) != 14 or row[::2] != [
            "PG_ALL",
            "volume",
            "capacity",
            "adjoint",
            "error",
            "side_cap",
            "cap_side",
        ]:
            raise ValueError("Malformed geometry row")
        values = dict(zip(row[::2], map(float, row[1::2])))
        if not (
            all(np.isfinite(v) for v in values.values())
            and abs(values["PG_ALL"] - angle) < 1e-14
            and abs(values["volume"] - volume) < 1e-7
            and all(0 <= values[k] < 1e-12 for k in ("capacity", "adjoint", "error"))
            and min(values["side_cap"], values["cap_side"]) >= 0
        ):
            raise ValueError("Invalid all-direction geometry")
        phases.append(values)
    if not (
        0 < int(tiles) < fragments
        and int(pieces) > 0
        and min(phases[3]["side_cap"], phases[3]["cap_side"]) > 0
    ):
        raise ValueError("Missing permutation or side-cap intersections")
    return dict(
        tiles=int(tiles), pieces=int(pieces), phases=phases, sha256=_sha256(log)
    )


def _all_timing(root):
    samples = {}
    cards = set()
    inputs = set()
    histories = set()
    digest = _build(root, "all")
    # Rebuild every control with the same executable. The old v_ logs
    # remain independent scientific controls, never timing baselines here.
    for label in ("A1", "S1", "F1", "F2", "S2", "A2"):
        name = "all_cost_" + label
        case = root / "evidence" / "analytic" / name
        card = _trace(case, digest)
        if not card.isdigit():
            raise ValueError("Invalid timing card")
        cards.add(card)
        command = (case / "command").read_text().split()[1:]
        method = [arg for arg in command if arg.startswith("pg.remap_volume=")]
        expected = {"A": [], "S": ["pg.remap_volume=2"], "F": ["pg.remap_volume=3"]}
        if method != expected[label[0]]:
            raise ValueError("Wrong timing method")
        inputs.add(tuple(arg for arg in command if arg not in method))
        prefix = {"A": "old_", "S": "v_", "F": "a_"}[label[0]]
        record = _wave(root, "shear2", 2, False, prefix, folder=name)[0]
        histories.add(record["sha256"])
        samples[label] = dict(
            seconds=record["seconds"],
            sha256=record["sha256"],
            remap=record.get("remap"),
            fragments=record["layout"]["fragments"],
        )
    if (
        len(cards) != 1
        or len(inputs) != 1
        or len(histories) != len(samples)
        or len({r["fragments"] for r in samples.values()}) != 1
    ):
        raise ValueError("Unmatched timing card or layout")
    return dict(gpu=cards.pop(), binary=digest, samples=samples)


def swept_study(root, *, full=False):
    def sphere(sub):
        data, audit = {}, {}
        cases = [
            ("A", f"prior/single{sub}", False),
            ("C", f"prior/geom{sub}", False),
            ("R", f"evidence/remap{sub}", True),
            ("S", f"evidence/swept{sub}", 2),
        ]
        if full:
            cases.append(("F", f"evidence/all{sub}", 3))
        for k, tag, method in cases:
            data[k], audit[k] = _read_case(
                root, tag, "A2" if k == "A" else "C2", sub, remap=method
            )
        return _compare(data, audit)

    if not full and _build(root, "try") == _build(root, "planes"):
        raise ValueError("Ambiguous sweep controls")
    if full:
        result = dict(
            geometry=_all_geometry(root),
            precision=precision(root, "a_"),
            diagnostics=noise(root, "a_"),
            packets=packets(root, swept=True, full=True),
            spheres={str(n): sphere(n) for n in (2, 4)},
            stability={
                name: _wave(root, name, 1, False, "a_", uniform=j)
                for j, name in enumerate(("rest10", "uniform10"), 1)
            },
            timing=_all_timing(root),
        )
        if not result["precision"]["passed"] or not all(
            v["passed"] for v in result["stability"].values()
        ):
            raise ValueError("All-direction convergence or long run failed")
        return result
    result = dict(
        geometry=_geometry(root / "evidence" / "rev.check"),
        matched=_matched(root),
        projected_arc_subset=precision(root, "s_"),
        swept=precision(root, "v_"),
        diagnostics=noise(root, "v_"),
        packets=packets(root, swept=True),
        spheres={str(n): sphere(n) for n in (2, 4)},
        stability={
            name: _wave(root, name, 1, False, "v_", uniform=j)
            for j, name in enumerate(("rest10", "uniform10"), 1)
        },
        timing=_timing(root, swept=True),
    )
    if not result["swept"]["passed"] or not all(
        v["passed"] for v in result["stability"].values()
    ):
        raise ValueError("Sweep convergence or long run failed")
    return result


def analyze(root, *, projected=False):
    report = dict(
        switches={str(n): switches(root, n, rotating=projected) for n in (2, 4)},
        original=precision(root, "old_"),
        trial=precision(root, ""),
        trial_diagnostics=noise(root, ""),
    )
    if projected:
        report.update(
            projected=precision(root, "p_"),
            diagnostics=noise(root, "p_"),
            packets=packets(root),
            timing=_timing(root),
            stability={
                name: _wave(root, name, 1, False, "p_", uniform=j)
                for j, name in enumerate(("rest10", "uniform10"), 1)
            },
        )
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--all-volume", action="store_true", help="Replay all-direction transport"
    )
    modes.add_argument(
        "--swept", action="store_true", help="Replay physical side-prism transport"
    )
    modes.add_argument(
        "--projected",
        action="store_true",
        help="Include the complete projected candidate",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            swept_study(args.root, full=args.all_volume)
            if args.swept or args.all_volume
            else analyze(args.root, projected=args.projected),
            indent=2,
            allow_nan=False,
        )
    )
