"""Compare co-located and split native-domain Pgram AA states on two GPUs."""

import argparse
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from .parallel import _devices, _launch
from .run import _sha256


def inspect(text, ranks, steps, config, first=0, *, incident=False, shape=1):
    rows = [v.split() for v in text.splitlines() if v.startswith("PG_")]

    def records(tag, size):
        result = {}
        for kind, *fields in rows:
            if kind != tag:
                continue
            index = int(fields[0])
            if len(fields) != size + 1 or index in result:
                raise ValueError(f"Bad {tag} at {index}")
            result[index] = fields[1:]
        return result

    if records("PG_PAIR_COMPLETE", 1) != {ranks: [str(steps)]}:
        raise ValueError("Incomplete Pgram step sequence")
    audits = records("PG_PAIR_AUDIT", 3)
    expected = {0, first, steps} | {i for i in (1, 2, 4) if first < i <= steps}
    if audits.keys() != expected:
        raise ValueError("Missing AA phases")
    for row in audits.values():
        if not all(
            0 <= float(v) < tol
            for v, tol in zip(row, (1.0e-12, 1.0e-12, 1.0e-11), strict=True)
        ):
            raise ValueError("Pgram pair or global imbalance")
    settings = records("PG_CONFIG", 5)
    if settings.keys() != set(range(ranks)) or any(
        tuple(map(float, row)) != (*config, steps) for row in settings.values()
    ):
        raise ValueError("Incorrect Pgram model, phase or step count")
    geometry = records("PG_GEOMETRY", 1)
    # Historical logs predate the capped-cylinder fixture.
    if shape not in (1, 2) or (
        (geometry or shape != 1) and geometry != {r: [str(shape)] for r in range(ranks)}
    ):
        raise ValueError("Missing or mismatched Pgram geometry")
    active = config[0] != 1 or config[1] != 0
    incoming = records("PG_INCIDENT", 2)
    if incident:
        if (
            not active
            or incoming.keys() != settings.keys()
            or any(
                row[0] != "1" or int(row[1]) <= 0 or int(row[1]) % 2
                for row in incoming.values()
            )
            or len({int(row[1]) for row in incoming.values()}) != 1
        ):
            raise ValueError("Missing or mismatched midpoint incident records")
    elif incoming:
        raise ValueError("Unexpected incident coupling")
    native = records("PG_NATIVE", 5)
    wire = records("PG_WIRE", 3)
    if native.keys() != set(range(ranks)) or wire.keys() != (
        set(range(2)) if ranks == 2 else set()
    ):
        raise ValueError("Missing domain ownership or exchange record")
    for key, row in native.items():
        n, band, slots, stress, chords = map(int, row)
        if not (
            0 < band <= n
            and slots == 19 * n
            and (band <= stress <= n if active else stress == 0)
            and chords > 0
        ):
            raise ValueError(f"Invalid native grid {key}")
    if any(int(v) <= 0 for row in wire.values() for v in row):
        raise ValueError("Missing surface messages")
    return dict(
        config=settings, ownership=native, traffic=wire, audit=audits, incident=incoming
    )


def compare(output, runs, steps):
    combined = runs[1]["ownership"][0]
    parts = runs[2]["ownership"]
    if runs[1]["incident"].get(0) != runs[2]["incident"].get(0):
        raise ValueError("Surfel count differs between runs")
    if any(
        sum(int(side[k]) for side in parts.values()) != int(combined[k])
        for k in range(4)
    ):
        raise ValueError("Replicated or missing native domain")
    if any(side[4] != combined[4] for side in parts.values()):
        raise ValueError("Chord table mismatch")
    checks = {}
    for t in sorted({1, 2, 4, steps}):
        ids = []
        volumes = np.zeros(36 * 48 * 48)
        for s in (0, 1):
            name = f"native-{s}-{t}.bin"
            a, b = (output / str(n) / name for n in (1, 2))
            data = np.fromfile(a, dtype=np.float64).reshape(-1, 32)
            if len(data) != int(parts[s][0]) or not np.isfinite(data).all():
                raise ValueError(f"Invalid population snapshot {name}")
            cells = data[:, 0].astype(np.int64)
            if (
                len(cells) == 0
                or cells[0] < 0
                or cells[-1] >= len(volumes)
                or np.any(cells != data[:, 0])
                or np.any(np.diff(cells) <= 0)
                or np.any(data[:, 1] <= 0)
                or np.any(data[:, 1] > 1)
                or not np.isin(data[:, 2], [0, 1]).all()
                or data[:, 2].sum() != int(parts[s][3])
            ):
                raise ValueError(f"Invalid native addresses {name}")
            volumes[cells] += data[:, 1]
            ids.append(len(data))
            checks[name] = _sha256(a)
            if _sha256(b) != checks[name]:
                raise ValueError(f"AA distribution, macro or stress differs in {name}")
        if np.max(np.abs(volumes - 1)) >= 1.0e-11 or sum(ids) != int(combined[0]):
            raise ValueError("Incomplete physical volume")
    return checks


def _restart(
    output, devices, exe, args, timeout, checks, steps, config, incident, shape
):
    rows = {}
    files = {}
    for n, t in ((1, 1), (2, 2)):
        source = output / f"save-{n}"
        target = output / f"restore-{3 - n}"
        source.mkdir()
        target.mkdir()
        path = (source / "checkpoint").resolve()
        _, saved = _launch(
            source,
            devices,
            n,
            exe,
            [f"pg.steps={t}", *args[1:], f"pg.checkpoint={path}"],
            timeout,
        )
        _, restored = _launch(
            target, devices, 3 - n, exe, [*args, f"pg.restart={path}"], timeout
        )
        ids = [
            line.split()[1:]
            for line in saved.splitlines()
            if line.startswith("PG_CHECKPOINT ")
        ]
        loaded = [
            line.split()[1:]
            for line in restored.splitlines()
            if line.startswith("PG_RESTORED ")
        ]
        if len(ids) != 1 or len(ids[0]) != 2 or ids[0][0] != str(t) or ids != loaded:
            raise ValueError("Checkpoint identity differs")
        inspect(saved, n, t, config, incident=incident, shape=shape)
        inspect(restored, 3 - n, steps, config, t, incident=incident, shape=shape)
        for root, times in ((source, {1, t}), (target, {t, 2, 4, steps})):
            for k in times:
                for side in (0, 1):
                    name = f"native-{side}-{k}.bin"
                    if _sha256(root / name) != checks[name]:
                        raise ValueError(f"Rank-change restart differs in {name}")
                    files[str((root / name).relative_to(output))] = checks[name]
        rows[t] = dict(identity=ids[0][1], source_ranks=n, target_ranks=3 - n)

    def reject(name, negative):
        work = output / name
        work.mkdir()
        try:
            _launch(work, devices, 2, exe, [*negative, f"pg.restart={path}"], timeout)
        except subprocess.CalledProcessError:
            log = (work / (exe.name + ".log")).read_text()
            if "Pgram checkpoint mismatch" not in log or "PG_PAIR_COMPLETE" in log:
                raise ValueError("Unrelated checkpoint failure") from None
        else:
            raise ValueError("Mismatched restart accepted")

    reject(
        "wrong-phase",
        [a for a in args if not a.startswith("pg.initial=")] + ["pg.initial=.31"],
    )
    if shape == 2:
        reject("wrong-shape", [a for a in args if not a.startswith("pg.shape=")])
    if incident:
        reject("wrong-coupling", [a for a in args if not a.startswith("pg.incident=")])
    return dict(
        transfers=rows,
        snapshots=files,
        rejected_mismatch=True,
        rejected_wrong_coupling=incident,
        rejected_wrong_shape=shape == 2,
    )


def run(
    build,
    output,
    steps=4,
    reverse=False,
    reference=False,
    timeout=300,
    restart=False,
    incident=False,
    shape=1,
):
    if shape not in (1, 2):
        raise ValueError("Expected a sphere or capped cylinder")
    if not 4 <= steps <= 65:
        raise ValueError("Require four to 65 steps")
    if reference and incident:
        raise ValueError("Incident transfer requires active stress")
    devices = _devices()
    exe = (build / "lbm3d_pgram_parallel").resolve(strict=True)
    tau, cs = (1.0, 0.0) if reference else (0.500144, 0.16)
    spin = -0.001 if reverse else 0.001
    initial = math.tau / 80 + (0.0015 if reverse else -0.0015)
    config = (tau, cs, spin, initial)
    args = [
        f"pg.steps={steps}",
        f"pg.tau={tau}",
        f"pg.cs={cs}",
        f"pg.spin={spin}",
        f"pg.initial={initial}",
    ]
    if shape == 2:
        args.append("pg.shape=2")
    if incident:
        args.append("pg.incident=1")
    digest = _sha256(exe)
    output.mkdir(parents=True, exist_ok=False)
    runs = {}
    report = dict(
        binary_sha256=digest,
        shape=shape,
        devices=devices,
        args=args,
        runs=runs,
        passed=False,
    )
    try:
        for n in (1, 2):
            work = output / str(n)
            work.mkdir()
            _, text = _launch(work, devices, n, exe, args, timeout)
            runs[n] = inspect(text, n, steps, config, incident=incident, shape=shape)
        report["snapshots"] = compare(output, runs, steps)
        if restart:
            report["restart"] = _restart(
                output,
                devices,
                exe,
                args,
                timeout,
                report["snapshots"],
                steps,
                config,
                incident,
                shape,
            )
        # Returning on just one rank would block its peer at the next exchange.
        work = output / "failure"
        work.mkdir()
        try:
            _launch(work, devices, 2, exe, [*args, "pg.fail=0"], timeout)
        except subprocess.CalledProcessError:
            log = (work / (exe.name + ".log")).read_text()
            if "PG_PAIR_FAILURE 1 91" not in log or "PG_PAIR_COMPLETE" in log:
                raise ValueError("Unrelated MPI failure") from None
        else:
            raise ValueError("Failed domain was accepted")
        if _sha256(exe) != digest:
            raise ValueError("Pgram executable changed")
        report["passed"] = True
    finally:
        (output / "summary.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
    # Preserve both sets on any failure. A confirmed match needs just
    # the hashes and audit records, not a copy of each timestep.
    for name, sha in report["snapshots"].items():
        for d in ("1", "2"):
            path = output / d / name
            if _sha256(path) != sha:
                raise ValueError("Snapshot changed after comparison")
            path.unlink()
    if restart:
        for name, digest in report["restart"]["snapshots"].items():
            if _sha256(output / name) != digest:
                raise ValueError("Restored snapshot changed after comparison")
            (output / name).unlink()
    print("Pgram domain comparison passed", len(report["snapshots"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--restart", action="store_true")
    parser.add_argument("--incident", action="store_true")
    parser.add_argument("--shape", type=int, choices=(1, 2), default=1)
    run(**vars(parser.parse_args()))
