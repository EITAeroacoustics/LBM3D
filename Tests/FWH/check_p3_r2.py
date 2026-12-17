"""Compile the independent CPU archive and exercise bounded two-rank failures."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time

import h5py

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from check_p3 import CORE, SPEC, options, run, read_frames  # noqa: E402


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


def cpu(args, work):
    src = ROOT / "Source"
    headers = [f"-I{src}/Output", f"-I{src}/Sampling"]
    fixture = HERE / "P3Archive.cpp"
    subprocess.run(
        ["c++", "-std=c++17", "-DFRAME_ONLY", "-fsyntax-only", *headers, fixture],
        check=True,
        timeout=30,
    )
    exe = work / "fixture"
    subprocess.run(
        [
            "mpicxx",
            "-std=c++20",
            "-DAMREX_SPACEDIM=3",
            "-DOMPI_SKIP_MPICXX",
            '-DLBM_VERSION="cpu"',
            "-fopenmp",
            f"-I{args.cpu_amrex}/include",
            f"-I{args.hdf5}/include",
            *headers,
            f"-I{src}/Input",
            f"-I{src}/CaseIO",
            fixture,
            src / "Output/SurfaceSeries.cpp",
            src / "CaseIO/BlockArchive.cpp",
            f"-L{args.cpu_amrex}/lib",
            "-lamrex_3d",
            f"-L{args.hdf5}/lib",
            "-lhdf5",
            "-lz",
            "-ldl",
            "-o",
            exe,
        ],
        check=True,
        timeout=90,
    )
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
    mpi(work, [exe], env)
    frames = list(read_frames(work / "pair.xdmf"))
    assert [f.step for f in frames] == [1, 2]
    for name in ("a", "b"):
        assert [f.fields[name]["velocity"][0, 0] for f in frames] == [2, 7]
    bad = work / "missing"
    bad.mkdir()
    mpi(bad, [exe, "missing"], env, "rank=1: surface_sampling incomplete")
    assert not (bad / "pair.xdmf").exists()
    with h5py.File(bad / "pair.h5") as f:
        assert (
            f["Metadata"].attrs["complete"] == 0
            and f["Metadata"].attrs["committed_count"] == 1
        )
    print(
        "PASS CPU writer, empty owner, borrowed views, repeated close, missing surface",
        flush=True,
    )


def fault_binary(args, root):
    # Reuse the exact production objects and device link. Never replace exaflow.
    obj = root / "inject.o"
    subprocess.run(
        [
            "mpicxx",
            "-std=c++17",
            f"-I{args.hdf5}/include",
            "-c",
            HERE / "P3Fault.cpp",
            "-o",
            obj,
        ],
        check=True,
        timeout=30,
    )
    link = shlex.split((args.build / "CMakeFiles/exaflow.dir/link.txt").read_text())
    exe = root / "fault"
    index = link.index("-o") + 1
    assert link[index] == "exaflow"
    link[index] = exe
    flags = [
        "-Wl,--wrap=" + name
        for name in (
            "H5Dcreate2",
            "H5Sselect_hyperslab",
            "H5Dwrite",
            "H5Fflush",
            "H5Fclose",
        )
    ]
    subprocess.run(
        [link[0], obj, *flags, *link[1:]], cwd=args.build, check=True, timeout=60
    )
    return exe


def gpu(args, root):
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[:2]
    assert len(set(devices)) == 2 and all(devices)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=",".join(devices),
        LBM_GPU_MAP=",".join(devices),
        OMP_NUM_THREADS="1",
    )
    exe = fault_binary(args, root)
    run(args.preprocess, root, CORE["TGV"])
    control = (
        CORE["BASE"].format(stop=4) + CORE["SAVE"].format(checkpoint=2) + options(SPEC)
    )
    for point in ("selection", "write", "flush", "close"):
        for rank in (0, 1):
            work = root / f"{point}{rank}"
            work.mkdir()
            (work / "package").symlink_to(root / "package")
            (work / "case.inputs").write_text(control)
            log, seconds = mpi(
                work,
                [sys.executable, CORE["RANK_WRAPPER"], exe, "--config", "case.inputs"],
                dict(env, P3_TEST_POINT=point, P3_TEST_RANK=str(rank)),
                f"rank={rank}: {point} ",
            )
            assert "P3_INJECT " + point in log and "FWH_FINISH" not in log, log
            assert (work / "state_2/Complete").is_file()
            assert (
                not (work / "state_4/Complete").exists()
                and not (work / "fwh.xdmf").exists()
            )
            with h5py.File(work / "fwh.h5") as f:
                attrs = f["Metadata"].attrs
                assert attrs["complete"] == 0
                assert attrs["committed_count"] == (4 if point == "close" else 2)
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    ROOT / "Postprocess/FWH/repair.py",
                    work / "state_2",
                    "--output",
                    work / "prefix",
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                env=dict(env, CUDA_VISIBLE_DEVICES=""),
                timeout=30,
            )
            assert [f.step for f in read_frames(work / "prefix.xdmf")] == [1, 2]
            print(
                f"PASS {point} rank={rank} exit={seconds:.3f}s recovered=2", flush=True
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
    if not __debug__:
        parser.error("enable assertions")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        cpu(args, Path(tmp))
        gpu(args, Path(tmp))
