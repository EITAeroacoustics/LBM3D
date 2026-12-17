"""E2: compare resolved controls, archived provenance and actual results."""

import argparse
import os
from pathlib import Path
import shlex
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from check_acceptance import invoke
from check_geometry import check, surface
from check_restart import ROOT, frames


def record(log, prefix):
    lines = [
        line.removeprefix(prefix)
        for line in log.splitlines()
        if line.startswith(prefix)
    ]
    check(len(lines) == 1, (prefix, lines))
    return dict(token.split("=", 1) for token in shlex.split(lines[0]))


def exercise(work, args):
    def launch(binary, text, mode="--config", ranks=2):
        (work / "job").write_text(text)
        before = set(work.rglob("*"))
        log = invoke(work, ranks, binary, mode, "job", cpu=binary != args.solver)
        after = set(work.rglob("*"))
        if mode != "--config":
            check(before == after and "CONFIG_OK" in log, "read-only check")
        elif binary != args.post:
            records = [
                path
                for path in after - before
                if path.name.startswith("lbm3d-") and path.name.endswith(".inputs")
            ]
            check(len(records) == 1, records)
            saved = records[0].read_text()
            for line in log.splitlines():
                if line.startswith(
                    ("# FWH_EFFECTIVE", "# FWH_AUTHORIZED", "# FWH surface=")
                ):
                    check(line in saved, line)
        return log

    pre = (
        (ROOT / "Examples/TGV3D/preprocess.inputs")
        .read_text()
        .replace("64 64 64", "32 32 32")
        .replace("= 32\ngrid.blocking", "= 16\ngrid.blocking")
    )
    pre += surface("shell", "box", lower_corner="9 9 9", upper_corner="15 15 15")
    for mode in ("--check-config", "--config"):
        log = launch(args.preprocess, pre, mode)
        check(
            "# FWH surface=shell" in log and "actual=" in log and "surface_id=" in log,
            log[-1200:],
        )
    base = """package.directory = package
fluid.kinematic_viscosity = 0.01
run.max_steps = 20
"""
    science = """fwh.reference_density = 1
fwh.reference_velocity = 0 0 0
fwh.group.g.surfaces = shell
fwh.group.g.interval = 1
fwh.group.g.end_l0_step = 20
"""
    controls = """fwh.group.g.start_l0_step = 0
fwh.group.g.batch_frames = 3
fwh.group.g.frames_per_file = 7
fwh.max_buffer_mib_per_rank = 4
"""
    parent = (
        base
        + science
        + """fwh.output_directory = parent
checkpoint.prefix = state
checkpoint.interval = 8
checkpoint.hdf5_driver = mpio
"""
    )
    restart = base + "restart.path = state_8\nfwh.restart_mode = continue\n"
    for label, text, n in [
        ("parent", parent, 1),
        ("minimal", restart + "fwh.output_directory = minimal\n", 2),
        ("full", restart + science + controls + "fwh.output_directory = full\n", 2),
    ]:
        reports = []
        for mode in ("--check-config", "--config"):
            log = launch(args.solver, text, mode, n)
            global_options = record(log, "# FWH_EFFECTIVE ")
            g = record(log, "# FWH_EFFECTIVE_GROUP ")
            source = {"parent": "default", "minimal": "checkpoint", "full": "input"}[
                label
            ]
            check(g["start_source"] == source and g["start_l0_step"] == "0", g)
            check(
                g["batch_source"]
                == g["volume_source"]
                == ("input" if label == "full" else "auto"),
                g,
            )
            expected = "checkpoint" if label == "minimal" else "input"
            check(
                global_options["reference_source"]
                == g["surfaces_source"]
                == g["interval_source"]
                == g["end_source"]
                == expected,
                g,
            )
            if label != "parent":
                auth = record(log, "# FWH_AUTHORIZED ")
                check(
                    auth["last_step"] == "8"
                    and auth["frames"] == "9"
                    and auth["parts"] == "1",
                    auth,
                )
                check(g["inherited_frames"] == "9" and g["planned_frames"] == "12", g)
            reports.append((global_options, g))
        check(reports[0] == reports[1], reports)
    log = launch(
        args.solver,
        restart + "fwh.output_directory = parent/nested\n",
        "--check-config",
    )
    check(
        "nested_output group=g" in log and not (work / "parent/nested").exists(),
        log[-1400:],
    )
    reference = frames(work / "parent", "g")
    check(
        len(reference) == 21
        and reference == frames(work / "minimal", "g") == frames(work / "full", "g"),
        "sample mismatch",
    )
    print(
        "PASS inherited, explicit, saved reports, authorized prefix and nested warning",
        flush=True,
    )
    (work / "points file.csv").write_text("id,x,y,z\n\nfar,70,16,16\nside,16,70,16\n")
    for label in ("minimal", "full"):
        config = f"""post.module = eitfwh
input.directory = {label}
observer.file = points file.csv
output.file = {label}.h5
"""
        if label == "full":
            config += """input.group = g
input.surfaces = shell
input.batch_frames = 16
eitfwh.domain = time
eitfwh.derivative = central4
resources.max_memory_mib_per_rank = 4
"""
        for mode in ("--verify", "--check-config", "--config"):
            log = launch(args.post, config, mode)
            options = record(log, "EITFWH_EFFECTIVE ")
            check(log.count("EITFWH_AUTHORIZED run=") == 2, log)
            check(
                options["observer_file"] == "points file.csv"
                and options["source_frames"] == "21",
                options,
            )
            if mode == "--verify":
                check(
                    options["domain"] == "not_applicable"
                    and options["surfaces_source"] == "full_group",
                    options,
                )
                continue
            check(
                options["group_source"] == ("input" if label == "full" else "manifest"),
                options,
            )
            check(
                options["derivative_source"]
                == options["domain_source"]
                == ("input" if label == "full" else "default"),
                options,
            )
            if mode == "--check-config":
                planned = options
            else:
                with h5py.File(work / (label + ".h5")) as result:
                    saved = record(
                        "effective " + result.attrs["effective_config"].decode(),
                        "effective ",
                    )
                    check(saved == planned == options, (saved, planned, options))
    with h5py.File(work / "minimal.h5") as left, h5py.File(work / "full.h5") as right:
        for i in ("0", "1"):
            a = left["shell"][i]
            b = right["shell"][i]
            check(a.attrs["observer_id"] == b.attrs["observer_id"], i)
            for key in a:
                check(np.array_equal(a[key][:], b[key][:]), key)
    print("PASS post provenance, read-only checks and identical time histories")
    spectral = """post.module = eitfwh
input.directory = minimal
observer.file = points file.csv
eitfwh.bins = 0 1
output.file = spectrum.h5
"""
    plan = record(launch(args.post, spectral, "--check-config"), "EITFWH_EFFECTIVE ")
    check(plan["domain_source"] == "bins" and plan["derivative"] == "i_omega", plan)
    launch(args.post, spectral)
    with h5py.File(work / "spectrum.h5") as result:
        saved = result.attrs["effective_config"].decode()
        check(record("effective " + saved, "effective ") == plan, saved)
    print("PASS inferred frequency domain and saved spectrum settings")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("preprocess", "solver", "post"):
        parser.add_argument("--" + name, type=Path, required=True)
    os.environ.setdefault("LBM_GPU_MAP", "0,1")
    with TemporaryDirectory() as work:
        exercise(Path(work), parser.parse_args())
