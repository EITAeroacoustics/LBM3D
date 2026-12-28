"""Run the installed exaflow verification cases on one four-GPU Linux host."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

FUNCTIONAL = ("tgv", "duct", "sphere")
REFINEMENT = "coarse_fine=chen2006_v1"
SCRIPTS = {
    "tgv": "TGV3D/T08_gpu_smoke.py",
    "duct": "SquareDuct/T14_square_duct.py",
    "scaling": "SquareDuctScaling/T16_square_duct_scaling.py",
}


def sha256(path):
    signature = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            signature.update(chunk)
    return signature.hexdigest()


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run(command, work, log, env):
    print("$", *command, file=log, flush=True)
    subprocess.run(
        command, cwd=work, env=env, check=True, stdout=log, stderr=subprocess.STDOUT
    )


def header_checksum(data):
    # The V3 completion marker hashes the raw header with an initial zero.
    value = 0
    for byte in data:
        value = (value ^ byte) * 1099511628211 & ((1 << 64) - 1)
    return str(value)


def check_snapshot(directory, step, package_header, driver="mpio"):
    # Pin the installed sphere's unit coarse spacing and 2:1 subcycling.
    # Keep the embedded case header opaque, including its final newline.
    if driver != "mpio":
        raise ValueError("Expected MPIO checkpoint")
    marker = (directory / "Complete").read_text().split()
    data = (directory / "Header").read_bytes()
    header = data.decode().split("\n", 14)
    if (
        len(marker) != 2
        or marker[0] != "LBM3D_RESTART_HDF5_3"
        or marker[1] != header_checksum(data)
        or len(header) != 15
        or header[5:9] != [f"{level} {step << level}" for level in range(4)]
        or header[0] != f"{marker[0]} {step} 4 mpio storage=2"
    ):
        raise ValueError(f"Unexpected four-level checkpoint in {directory}")
    methods = [token for token in header[9].split() if token.startswith("coarse_fine=")]
    if methods != [REFINEMENT]:
        raise ValueError(f"Expected {REFINEMENT} in {directory}")
    if header[10:14] != ["dt 0 1", "dt 1 0.5", "dt 2 0.25", "dt 3 0.125"]:
        raise ValueError(f"Unexpected level time steps in {directory}")
    if not package_header.startswith("LBM3D_CASE_V25\n") or header[14] != package_header:
        raise ValueError(f"Case header mismatch in {directory}")
    return header[1:5], header[5:]


def check_restart(solver, directory, config, ranks, step, log, env, driver="mpio"):
    if driver != "mpio":
        raise ValueError("Expected MPIO checkpoint")
    # Let the production reader validate its full metadata and HDF5 contract.
    # One rank suffices for preflight, which neither restores nor advances AA.
    path = f"../r{ranks}/state_{step}"
    inputs = f"r{ranks}-restart-{step}.inputs"
    (directory / inputs).write_text(config + f"\nrestart.path = {path}\n")
    start = log.tell()
    run(["mpirun", "-np", "1", *solver, "--check-config", inputs], directory, log, env)
    log.seek(start)
    lines = log.read().splitlines()
    restarts = [line for line in lines if line.startswith("LBM_RESTART ")]
    keys = ("coarse_fine=", "restart=", "restart_step=", "read_driver=")
    plans = [
        [token for token in line.split() if token.startswith(keys)]
        for line in lines
        if line.startswith("# plan ")
    ]
    expected = [
        REFINEMENT,
        f"restart={path}",
        f"restart_step={step}",
        f"read_driver={driver}",
    ]
    if (
        restarts != [f"LBM_RESTART path={path} step={step} driver={driver}"]
        or plans != [expected]
        or lines.count("# CONFIG_OK solve") != 1
    ):
        raise ValueError(f"Missing or inconsistent restart diagnostics for {path}")


def sphere(root, bench, out, log, env):
    out.mkdir()
    wrapper = bench / "TGV3D/rank_gpu.py"
    solver = [sys.executable, wrapper, root / "bin/exaflow"]
    writer = root / "bin/exaflow_preprocess"
    compare = root / "verification/bin/lbm3d_compare_state"
    checks = []
    restarts = []
    references = {}
    with tempfile.TemporaryDirectory(dir=out) as temporary:
        work = Path(temporary) / "case"
        shutil.copytree(root / "share/exaflow/RefinedSphere3D", work)
        # Preserve the mixed-boundary template and keep large outputs temporary.
        config, changed = re.subn(
            r"(?m)^package\.directory\s*=\s*package[ \t]*$",
            "package.directory = ../package",
            (work / "run.inputs").read_text(),
        )
        if changed != 1:
            raise ValueError("Unexpected package directory in RefinedSphere3D")
        for option in ("--check-config", "--config"):
            run(
                ["mpirun", "-np", "2", writer, option, "preprocess.inputs"],
                work,
                log,
                env,
            )
        package_header = (work / "package/Header").read_bytes().decode()
        # The template requests new XDMF outputs. Preflight in a clean sibling
        # directory so the producer's existing files cannot collide with them.
        reader = work / "reader"
        reader.mkdir()
        for ranks in (1, 2, 4):
            directory = work / f"r{ranks}"
            directory.mkdir()
            inputs = "run.inputs"
            (directory / inputs).write_text(
                config + "\ncheckpoint.prefix = state\n"
                "checkpoint.interval = 1\n"
            )
            shutil.copyfile(directory / inputs, out / f"r{ranks}.inputs")
            for option in ("--check-config", "--config"):
                run(
                    ["mpirun", "-np", str(ranks), *solver, option, inputs],
                    directory,
                    log,
                    env,
                )
            for step in (1, 2):
                current = directory / f"state_{step}"
                reference = work / f"r1/state_{step}"
                identities, metadata = check_snapshot(current, step, package_header)
                check_restart(solver, reader, config, ranks, step, log, env)
                restarts.append(
                    {"writer_ranks": ranks, "reader_ranks": 1, "step": step}
                )
                if ranks == 1:
                    references[step] = identities, metadata
                    continue
                reference_ids, expected = references[step]
                if metadata != expected:
                    raise ValueError(
                        f"Checkpoint metadata mismatch at step {step}, ranks={ranks}"
                    )
                for level in range(4):
                    archive = f"AA_{level}/State.h5"
                    run(
                        [
                            compare,
                            reference / archive,
                            current / archive,
                            reference_ids[level],
                            identities[level],
                        ],
                        work,
                        log,
                        env,
                    )
                checks.append({"step": step, "ranks": ranks, "levels": 4})
    save(
        out / "result.json",
        {
            "status": "passed",
            "against_ranks": 1,
            "checks": checks,
            "restart_preflights": restarts,
        },
    )


def records(result, key, expected):
    table = result.get(key)
    if (
        not isinstance(table, dict)
        or table.keys() != expected
        or any(not isinstance(row, dict) or not row for row in table.values())
    ):
        raise ValueError(f"Incomplete {key} in verification result")
    return table


def check_scaling(result, args):
    if args.launch_config:
        requested = json.loads(args.launch_config.read_text())
        for key, value in requested.items():
            if result.get(key) != value:
                raise ValueError(f"T16 launch configuration mismatch: {key}")
    isolation = args.resource_isolation or "unconfirmed"
    evidence = (args.isolation_evidence or "").strip()
    eligible = result.get("performance_eligible")
    if (
        not isinstance(eligible, bool)
        or result.get("resource_isolation") != isolation
        or result.get("isolation_evidence") != evidence
        or (
            eligible and (args.repeats != 3 or isolation != "exclusive" or not evidence)
        )
        or result.get("repeats") != args.repeats
        or result.get("warmup_steps") != 10
        or result.get("timed_steps") != 20
    ):
        raise ValueError("Invalid scaling window or performance eligibility")
    expected = [
        (ranks, repeat) for ranks in (1, 2, 4) for repeat in range(1, args.repeats + 1)
    ]
    for mode, data in records(result, "modes", {"strong", "weak"}).items():
        runs = data.get("runs")
        if data.get("grid_size") != args.grid or not isinstance(runs, list):
            raise ValueError(f"Expected grid {args.grid} for {mode} scaling")
        measured = []
        for run in runs:
            if not isinstance(run, dict):
                raise ValueError(f"Invalid {mode} scaling record")
            ranks, repeat, seconds = (
                run.get("gpus"),
                run.get("repeat"),
                run.get("sec_per_step"),
            )
            if (
                type(ranks) is not int
                or type(repeat) is not int
                or type(seconds) not in (int, float)
                or seconds <= 0
                or not math.isfinite(seconds)
            ):
                raise ValueError(f"Invalid {mode} scaling measurement")
            measured.append((ranks, repeat))
        if sorted(measured) != expected:
            raise ValueError(f"Incomplete {mode} scaling measurements")


def check_result(name, result, programs, args):
    # Each case owns its numerical criteria. The installed entry point checks
    # that the report covers the requested runs and names the programs used.
    if not isinstance(result, dict) or result.get("status") != "passed":
        raise ValueError(f"{name} did not report success")
    if name == "sphere":
        expected = [
            {"step": step, "ranks": ranks, "levels": 4}
            for ranks in (2, 4)
            for step in (1, 2)
        ]
        if result.get("against_ranks") != 1 or result.get("checks") != expected:
            raise ValueError("Incomplete sphere checkpoint comparisons")
        if result.get("restart_preflights") != [
            {"writer_ranks": ranks, "reader_ranks": 1, "step": step}
            for ranks in (1, 2, 4)
            for step in (1, 2)
        ]:
            raise ValueError("Incomplete sphere restart preflights")
        return
    solver = "verification/bin/exaflow" if name == "scaling" else "bin/exaflow"
    digest = "solver_sha256" if name == "scaling" else "binary_sha256"
    if (
        result.get(digest) != programs[solver]
        or result.get("preprocess_sha256") != programs["bin/exaflow_preprocess"]
    ):
        raise ValueError(f"{name} program checksums do not match the installation")
    if name == "scaling":
        check_scaling(result, args)
        return
    comparisons = {"2:10", "2:11", "4:10", "4:11"}
    expected = (
        {"1:0", "1:10", "1:11"} | comparisons
        if name == "tgv"
        else {"n16_r1", "n32_r1", "n64_r1", "n32_r2", "n32_r4"}
    )
    for key, run in records(result, "runs", expected).items():
        if not isinstance(run.get("metrics"), dict) or not run["metrics"]:
            raise ValueError(f"Missing metrics for {name} run {key}")
    if name == "tgv":
        pairs = records(result, "comparisons", comparisons)
        if any(
            pair.get("position_hashes_match") is not True for pair in pairs.values()
        ):
            raise ValueError("TGV position hashes did not match")
    elif name == "duct":
        records(
            result,
            "convergence",
            {"relative_l2", "steady_relative_l2", "speed_relative_l2"},
        )


def execute(root, args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    bench = root / "verification/share/exaflow/benchmarks"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONOPTIMIZE", None)
    env.pop("LBM_FIELD_FIFO", None)
    env.pop("LBM_GPU_MAP", None)
    report = {"status": "running", "cases": {}, "programs": {}}
    summary = out / "summary.json"
    save(summary, report)
    item = {}
    try:
        for name in FUNCTIONAL if args.case == "standard" else (args.case,):
            print(f"Running {name}", flush=True)
            item = {"status": "running", "log": f"{name}.log"}
            report["cases"][name] = item
            save(summary, report)
            solver = "verification/bin/exaflow" if name == "scaling" else "bin/exaflow"
            programs = ["bin/exaflow_preprocess", solver]
            if name == "sphere":
                programs.append("verification/bin/lbm3d_compare_state")
            for program in programs:
                if program not in report["programs"]:
                    report["programs"][program] = sha256(root / program)
            with (out / item["log"]).open("x+") as log:
                if name == "sphere":
                    sphere(
                        root, bench, out / name, log, dict(env, LBM_GPU_MAP="0,1,2,3")
                    )
                else:
                    command = [
                        sys.executable,
                        "-B",
                        bench / SCRIPTS[name],
                        root / solver,
                        out / name,
                        "--preprocess",
                        root / "bin/exaflow_preprocess",
                    ]
                    if name == "tgv":
                        command.extend(
                            [
                                "--template",
                                root / "share/exaflow/TGV3D/preprocess.inputs",
                            ]
                        )
                    if name == "scaling":
                        command.extend(
                            ["--grid", str(args.grid), "--repeats", str(args.repeats)]
                        )
                        if args.resource_isolation:
                            command.extend(
                                ["--resource-isolation", args.resource_isolation]
                            )
                        if args.isolation_evidence:
                            command.extend(
                                ["--isolation-evidence", args.isolation_evidence]
                            )
                        if args.launch_config:
                            command.extend(
                                [
                                    "--launch-config",
                                    args.launch_config.resolve(strict=True),
                                ]
                            )
                    run(command, out, log, env)
            result = json.loads((out / name / "result.json").read_text())
            check_result(name, result, report["programs"], args)
            if name == "scaling":
                item["performance_eligible"] = result["performance_eligible"]
                item["mpi_options"] = result["mpi_options"]
            item["status"] = "passed"
            save(summary, report)
        report["status"] = "passed"
    except (
        OSError,
        ValueError,
        KeyError,
        subprocess.CalledProcessError,
        KeyboardInterrupt,
    ) as error:
        report["status"] = "failed"
        item["status"] = "failed"
        item["error"] = str(error) or type(error).__name__
        raise
    finally:
        save(summary, report)
        print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for logs and JSON")
    parser.add_argument(
        "--case", choices=("standard", *FUNCTIONAL, "scaling"), default="standard"
    )
    parser.add_argument("--grid", type=int, choices=(128, 256, 512))
    parser.add_argument("--repeats", type=int, choices=(1, 2, 3))
    parser.add_argument(
        "--launch-config",
        type=Path,
        help="T16 MPI options and placement JSON (workstation.json selects UCX)",
    )
    parser.add_argument(
        "--resource-isolation", choices=("shared", "unconfirmed", "exclusive")
    )
    parser.add_argument(
        "--isolation-evidence", help="Required to declare an exclusive T16 run"
    )
    args = parser.parse_args()
    if "OMPI_COMM_WORLD_RANK" in os.environ:
        parser.error("run once outside mpirun; the verification cases launch MPI")
    if args.case != "scaling" and "CUDA_VISIBLE_DEVICES" in os.environ:
        parser.error("functional checks require an unmasked four-GPU host")
    if (
        args.resource_isolation == "exclusive"
        and not (args.isolation_evidence or "").strip()
    ):
        parser.error("exclusive T16 timing requires --isolation-evidence")
    if args.case != "scaling" and (
        args.grid
        or args.repeats
        or args.launch_config
        or args.resource_isolation
        or args.isolation_evidence
    ):
        parser.error("timing options require --case scaling")
    args.grid = args.grid or 128
    args.repeats = args.repeats or 3
    try:
        execute(Path(__file__).resolve().parents[2], args)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Verification failed: {error}\n")


if __name__ == "__main__":
    main()
