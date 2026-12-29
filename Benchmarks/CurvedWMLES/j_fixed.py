"""Run or audit the selected J configuration on one existing V25 sphere package."""

import argparse
from hashlib import sha256
import json
from math import isclose, isfinite
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
from production_check import check_mpi_exit, launch_prefix, records as entries
from near_wall import measure
from pressure_modes import compare
from report import audit
from ring_flux import records, summarize
from sphere_test_common import REFINED_CHECK
from T34_sparse_sphere_bits import surfel_exits


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def launch(solver, source, folder, steps, flags, ranks=1):
    prefix, env = launch_prefix(os.environ, ranks, gpu=True, unbound=True)
    folder.mkdir()
    shutil.copyfile(source / "test.inputs", folder / "test.inputs")
    with (folder / "trace.log").open("xb") as output:
        return subprocess.run(
            [
                *prefix,
                str(solver),
                "test.inputs",
                f"test.steps={steps}",
                "test.wall_audit=1",
                "physics.nu=0.000012",
                *flags,
            ],
            cwd=folder,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            env=dict(env, LBM_REFINEMENT_FIELD_FIFO="/dev/null"),
        ).returncode


def flags(law, stride):
    # Only the law varies. In particular, zero-volume storage is quiescent
    # AND isolated. Do not remove it from the full-domain Mach check.
    if law not in ("spalding", "pge"):
        raise ValueError(law)
    args = [
        "test.incident_return=j",
        "test.wall_law=" + law,
        "test.wall_probe=wall",
        f"test.probe_interval={2 * stride}",
        "test.isolate_solid=1",
        "test.rest_solid=1",
    ]
    if law == "spalding":
        # The full-activation ring observer requires the Spalding closure.
        args.append(f"test.ring_interval={stride}")
    return args


def check_startup(raw, d, steps, ranks):
    (check,) = REFINED_CHECK.findall(raw)
    dt = 96 / d
    volume, mass = map(float, check[5:])
    if (
        raw.count("REFINED_SURFEL_CHECK") != 1
        or int(check[0]) != ranks
        or check[1] != "1"
        or check[2] != ",".join(str(steps << level) for level in range(4))
        or not isclose(float(check[3]), steps * dt, rel_tol=1e-12)
        or not isclose(float(check[4]), dt, rel_tol=1e-12)
        or not (isfinite(volume) and isfinite(mass) and 0 < mass < 2 * volume)
    ):
        raise ValueError("Wrong J startup completion, rank count or clock")
    surfel_exits(raw, ranks)


def verify(log, law, steps, *, startup_case=None):
    raw = log.read_text()
    check_mpi_exit(raw)
    if startup_case:
        d, ranks = startup_case
        check_startup(raw, d, steps, ranks)
    text = raw.splitlines()
    control = {}
    for key, tag in [
        ("law", "WALL_LAW"),
        ("plan", "INCIDENT_PLAN"),
        ("check", "INCIDENT_CHECK"),
        ("oracle", "J_RETURN_CHECK"),
    ]:
        (control[key],) = entries(raw, tag)
    check = control["check"]
    if (
        control["law"]["name"] != law
        or int(control["plan"]["rule"]) != 1
        or int(check["steps"]) != steps * 8
        or int(control["oracle"]["invalid_rejected"]) != 2
        or not all(
            0 <= float(x) < 1e-11
            for x in (
                control["plan"]["geometry"],
                check["mass"],
                check["momentum"],
                control["oracle"]["error"],
            )
        )
    ):
        raise ValueError(f"Invalid J moments at {log}")
    if law == "pge":
        (control["pressure"],) = entries(raw, "PGE_PLAN")
        if not (
            int(control["pressure"]["patches"]) > 0
            and 0 <= float(control["pressure"]["stencil_error"]) < 1e-11
        ):
            raise ValueError(f"Invalid pressure stencil at {log}")
    # Preserve the optional plane check for archived fixed-window runs.
    if startup_case or entries(raw, "J_PLANE"):
        (plane,) = entries(raw, "J_PLANE")
        if not abs(float(plane["error"]) - 1e-5) < 1e-13:
            raise ValueError(f"Changed J plane reference at {log}")
    closure = "pge" if law == "pge" else "spalding_viscosity"
    required = {
        f"EB_WALL closure={closure} retain_sgs=0 project_shear=4",
        "WALL_SHAPE mode=0",
        "WALL_RECONSTRUCTION order=2 filter=1",
        "WALL_ARRIVAL fraction=1",
        "WALL_MEMORY steps=0",
        "WALL_ISOLATION enabled=1",
        "WALL_SOLID_REST enabled=1",
    }
    if (
        not required.issubset(text)
        or not any(x.startswith("WALL_SUPPORT shared=1 ") for x in text)
        or not any(x.startswith("WALL_SAMPLING target=1 ") for x in text)
        or any(x.startswith(("CONTACT_PLAN ", "JOINT_PLAN ")) for x in text)
        or int(control["plan"]["limited"])
        or float(control["plan"]["min_gain"]) != 1.0
    ):
        raise ValueError(f"Not the fixed J configuration at {log}")
    return control


def fixed_case(d, law, solver=None):
    if d not in (48, 72, 96):
        raise ValueError(d)
    source = Path(f"d{d}")
    out = Path(f"fixed-{law}-D{d}")
    stride = d * 25 // 8
    steps = 10 * stride
    settings = flags(law, stride)
    if solver and launch(solver.resolve(), source, out, steps, settings):
        raise RuntimeError(f"J failed, see {out}/trace.log")
    log = out / "trace.log"
    if digest(out / "test.inputs") != digest(source / "test.inputs"):
        raise ValueError("Input changed")
    result = dict(
        flags=settings,
        inputs=digest(out / "test.inputs"),
        audit=audit(log, 0.1, steps),
        control=verify(log, law, steps),
    )
    if solver:
        result["binary"] = digest(solver.resolve())
    result["snapshots"] = measure(
        out, source / "package", d, [stride * k for k in (6, 8, 10)]
    )
    if law == "spalding":
        checks, values, dt = records(log)
        if [int(x["step"]) for x in checks] != list(
            range(stride, steps + 1, stride)
        ) or np.any(abs(dt - 300) > 1e-12):
            raise ValueError("Unexpected pressure windows")
        second = summarize(values[5:], dt[5:].sum(), True)
        force = second["cd"]
        if (
            abs(second["full_fraction"] - 1) > 1e-12
            or force["full_error"] >= 1e-10
            or abs(force["raw"] - result["audit"]["cd_second_half"]) > 1e-9
        ):
            raise ValueError("Wall traction differs from target or observed load")
        result.update(cd=force, pressure=compare(second))
    return result


def startup(d, law, ranks, solver):
    steps = d * 5 // 4
    out = Path(f"start-{law}-D{d}-r{ranks}")
    source = Path(f"d{d}")
    args = [
        "test.incident_return=j",
        f"test.wall_law={law}",
        "test.isolate_solid=1",
        "test.rest_solid=1",
    ]
    if solver and launch(solver.resolve(), source, out, steps, args, ranks):
        raise RuntimeError(out)
    log = out / "trace.log"
    if digest(out / "test.inputs") != digest(source / "test.inputs"):
        raise ValueError("Input changed")
    control = verify(log, law, steps, startup_case=(d, ranks))
    if "pressure" in control and (int(control["pressure"]["remote"]) > 0) != (
        ranks == 2
    ):
        raise ValueError("Pressure seam was not exercised as requested")
    return dict(audit=audit(log, 0.1, steps), control=control, ranks=ranks, flags=args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diameter", type=int, choices=(48, 72, 96))
    parser.add_argument("--law", choices=("spalding", "pge"), default="spalding")
    parser.add_argument("--solver", type=Path, help="Omit to recheck the existing run.")
    parser.add_argument(
        "--startup-ranks",
        type=int,
        choices=(1, 2),
        help="Audit every level step through Ut/D=1, without ring or snapshot probes",
    )
    args = parser.parse_args()
    result = (
        startup(args.diameter, args.law, args.startup_ranks, args.solver)
        if args.startup_ranks
        else fixed_case(args.diameter, args.law, args.solver)
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result["audit"]["state_and_ledger_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
