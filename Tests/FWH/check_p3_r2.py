"""Compile the independent CPU archive and exercise bounded two-rank failures."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from check_p3 import (  # noqa: E402
    locked_build,
    storage_driver,
    archive_fixture,
    CORE,
    SPEC,
    options,
    run,
    read_frames,
)
from check_p3_r3 import build_trace, check_hdf5  # noqa: E402


def mpi(cwd, command, env, reason=None):
    start = time.monotonic()
    result = subprocess.run(
        ["mpirun", "--bind-to", "none", "-np", "2", *command],
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=30,
    )
    elapsed = time.monotonic() - start
    if reason:
        assert result.returncode != 0 and reason in result.stdout, result.stdout
    else:
        assert result.returncode == 0, result.stdout
    return result.stdout, elapsed


def isolated_cpu(args):
    build = args.build / "fwh-cpu"
    # Lock the parent before creating the child. Direct builds of the
    # child use its own lock, so hold both through the configuration.
    with locked_build(args.build):
        build.mkdir(exist_ok=True)
        with locked_build(build) as compile_targets:
            subprocess.run(
                [
                    "cmake",
                    "-S",
                    ROOT,
                    "-B",
                    build,
                    "-DLBM_PREPROCESS_ONLY=ON",
                    "-UAMReX_DIR",
                    "-UHDF5_DIR",
                    f"-DCMAKE_PREFIX_PATH={args.cpu_amrex.resolve(strict=True)};{args.hdf5.resolve(strict=True)}",
                    f"-DHDF5_ROOT={args.hdf5}",
                ],
                check=True,
                timeout=90,
            )
            check_hdf5(args, build)
            compile_targets(["fwh_archive_contract"], jobs=2, timeout=300)
    return build / "fwh_archive_contract"


def candidate_cpu(args):
    from Tools.runtime_candidate import R2_TARGET, source_id, verify

    root = args.preprocess.parent
    if args.preprocess.name != "exaflow_preprocess":
        raise ValueError("Expected the candidate exaflow_preprocess")
    with locked_build(root):
        cache = verify(root, "cpu", source_id(ROOT), require_r2=True)
        for key, prefix in (("AMReX_DIR", args.cpu_amrex), ("HDF5_DIR", args.hdf5)):
            location = Path(cache[key]).resolve(strict=True)
            if not location.is_relative_to(prefix.resolve(strict=True)):
                raise ValueError(f"Candidate {key}={location} outside {prefix}")
        return root / R2_TARGET


def cpu(args, work):
    exe = candidate_cpu(args) if args.reuse_cpu else isolated_cpu(args)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
    mpi(work, [exe], env)
    frames = list(read_frames(work / "pair.xdmf"))
    assert [f.step for f in frames] == [1, 2]
    for name in ("a", "b"):
        assert [f.fields[name]["velocity"][0, 0] for f in frames] == [2, 7]
    invalid = work / "invalid-driver"
    invalid.mkdir()
    mpi(invalid, [exe, "invalid-driver"], env, "hdf5_driver must be auto or mpio")
    assert not list(invalid.glob("pair.*"))
    # A cyclic parent yields ELOOP even with elevated filesystem privileges.
    lookup = work / "lookup-error"
    lookup.mkdir()
    (lookup / "loop").symlink_to("loop")
    mpi(lookup, [exe, "lookup-error"], env, "Parallel archive rank=0: loop/pair.h5")
    assert (lookup / "loop").is_symlink() and not list(lookup.glob("pair.*"))
    resume = work / "restart"
    resume.mkdir()
    mpi(resume, [exe, "restart"], env)
    for name in ("pair", "child"):
        assert storage_driver(resume / f"{name}.h5") == "mpio"
    assert not list(resume.glob(".fwh-history-*"))
    child = list(read_frames(resume / "child.xdmf"))
    assert [(f.step, f.segment_start) for f in child] == [(1, True), (2, True)]
    for frame, ref in zip(child, frames, strict=True):
        for name in ("a", "b"):
            for key, data in ref.fields[name].items():
                assert frame.fields[name][key].tobytes() == data.tobytes()
    failures = {
        "missing": "rank=1: surface_sampling incomplete",
        "restart-missing": "rank=1: surface_sampling incomplete",
        "late": "rank=0: surface_sampling incomplete",
    }
    if sys.platform.startswith("linux"):
        failures["restart-attribute"] = "invalid MPIO storage marker"
    for mode, reason in failures.items():
        bad = work / mode
        bad.mkdir()
        log, _ = mpi(bad, [exe, mode], env, reason)
        if mode == "restart-attribute":
            assert "P3_INJECT stage-attribute" in log and "rank=0:" in log, log
        assert not (bad / "pair.xdmf").exists()
        assert not list(bad.glob("child.*")) and not list(bad.glob(".fwh-history-*"))
        with archive_fixture(bad / "pair.h5") as f:
            assert (
                f["Metadata"].attrs["complete"] == 0
                and f["Metadata"].attrs["committed_count"] == 1
            )
            for name, fields in frames[0].fields.items():
                group = f[f"/Surfaces/{name}/Fields/00000000"]
                for key, expected in fields.items():
                    assert group[key][...].tobytes() == expected.tobytes()
    if "restart-attribute" in failures:
        print("PASS restart attribute failure")
    print(
        "PASS CPU writer, empty owner, borrowed views, repeated close, missing surface, "
        "cleanup and sampling window",
        flush=True,
    )


def gpu(args, root):
    devices = CORE["selected_devices"](os.environ, 2)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=",".join(devices),
        LBM_GPU_MAP=",".join(devices),
        OMP_NUM_THREADS="1",
    )
    exe = build_trace(args, "fwh_fault")
    run(args.preprocess, root, CORE["TGV"])
    control = (
        CORE["BASE"].format(stop=4) + CORE["SAVE"].format(checkpoint=2) + options(SPEC)
    )
    for case in ("selection", "write", "flush", "commit", "close", "full"):
        full = case == "full"
        point = "flush" if full else case
        operation = "flush" if point == "commit" else point
        first = 8 if full else 2
        inputs = control
        if full:
            inputs = (
                CORE["BASE"].format(stop=17)
                + CORE["SAVE"].format(checkpoint=first)
                + options(SPEC)
            )
        for rank in (0, 1):
            work = root / f"{case}{rank}"
            work.mkdir()
            (work / "package").symlink_to(root / "package")
            (work / "case.inputs").write_text(inputs)
            fault = dict(env, P3_TEST_POINT=point, P3_TEST_RANK=str(rank))
            if full:
                fault["P3_TEST_FULL_BATCH"] = "1"
            log, seconds = mpi(
                work,
                [sys.executable, CORE["RANK_WRAPPER"], exe, "--config", "case.inputs"],
                fault,
                f"rank={rank}: {operation} ",
            )
            assert "P3_INJECT " + point in log and "FWH_FINISH" not in log, log
            assert (work / f"state_{first}/Complete").is_file()
            assert (
                not (work / f"state_{2 * first}/Complete").exists()
                and not (work / "fwh.xdmf").exists()
            )
            assert not list(work.glob(".fwh-history-*"))
            # The real second flush or close succeeded before injection. The
            # disk count can be ahead of the authorized prefix used by repair.
            committed = 4 if point in ("commit", "close") else first
            with archive_fixture(work / "fwh.h5") as f:
                attrs = f["Metadata"].attrs
                assert attrs["complete"] == 0
                assert attrs["committed_count"] == committed
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    ROOT / "Postprocess/FWH/repair.py",
                    work / f"state_{first}",
                    "--output",
                    work / "prefix",
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                env=dict(env, CUDA_VISIBLE_DEVICES=""),
                timeout=30,
            )
            assert [f.step for f in read_frames(work / "prefix.xdmf")] == list(
                range(1, first + 1)
            )
            print(
                f"PASS {case} rank={rank} exit={seconds:.3f}s committed={committed} recovered={first}",
                flush=True,
            )

    work = root / "marker"
    work.mkdir()
    (work / "package").symlink_to(root / "package")
    (work / "case.inputs").write_text(control)
    log, seconds = mpi(
        work,
        [sys.executable, CORE["RANK_WRAPPER"], exe, "--config", "case.inputs"],
        dict(env, P3_TEST_POINT="marker", P3_TEST_RANK="0"),
        "Failed to publish checkpoint",
    )
    assert (work / "state_4/Complete").read_bytes() == b"protected"
    assert not (work / "fwh.xdmf").exists() and "FWH_FINISH" not in log
    print(f"PASS competing checkpoint marker protected exit={seconds:.3f}s", flush=True)
    # A truncated parent must not be published or silently treated as legacy.
    data = work / "fwh.h5"
    with data.open("r+b") as file:
        file.truncate(data.stat().st_size // 2)
    (work / "case.inputs").write_text(
        CORE["BASE"].format(stop=4)
        + "restart.path = state_2\n"
        + options(SPEC, "envelope", "continued")
    )
    mpi(
        work,
        [
            sys.executable,
            CORE["RANK_WRAPPER"],
            args.build / "exaflow",
            "--check-config",
            "case.inputs",
        ],
        env,
        "fwh.h5",
    )
    assert not list(work.glob("continued.*"))
    print("PASS truncated parent rejected, no new pair", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cpu-amrex", "hdf5", "build", "preprocess"):
        parser.add_argument(
            "--" + name, type=lambda p: Path(p).resolve(), required=True
        )
    parser.add_argument(
        "--reuse-cpu",
        action="store_true",
        help="use the verified --with-r2 CPU candidate beside --preprocess",
    )
    if not __debug__:
        parser.error("enable assertions")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        cpu(args, Path(tmp))
        gpu(args, Path(tmp))
