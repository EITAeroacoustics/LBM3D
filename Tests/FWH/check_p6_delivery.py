"""Audit an independent CPU kit. Optionally exercise an authorized real checkpoint."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(args, temp):
    env = dict(
        PATH="/usr/bin:/bin",
        HOME=str(temp),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        LC_ALL="C.UTF-8",
    )
    python = args.python.absolute()
    kit = args.archive or temp / "exaflow-fwh.tar.gz"
    if not args.archive:
        subprocess.run(
            [sys.executable, "-B", ROOT / "Tools/package_fwh.py"], cwd=temp, check=True
        )
    print("archive", digest(kit), flush=True)
    with tarfile.open(kit) as tar:
        for f in tar:
            assert (
                f.isfile()
                and Path(f.name).parts[0] == "exaflow-fwh"
                and ".." not in Path(f.name).parts
            )
            tar.extract(f, temp)
    source = temp / "exaflow-fwh"
    manifest = json.loads((source / "manifest.json").read_text())
    assert manifest["name"] == "exaflow-fwh"
    assert manifest["version"] == "2.0"
    assert manifest["format"] == "EXAFLOW_FWH_V2"
    modules = {"acoustic", "job", "rotating", "motion", "replay", "repair", "mpio"}
    modules.add("native")
    expected = {f"lib/Postprocess/FWH/{n}.py" for n in modules} | {
        "manual.html",
        "INSTALL.md",
        "install.py",
    }
    expected |= {
        f"examples/{case}/{name}"
        for case in ["fixed", "rotor"]
        for name in ["job.inputs", "observers.csv", "fwh.xdmf", "fwh.h5"]
    }
    assert set(manifest["files"]) == expected
    assert {
        str(p.relative_to(source)) for p in source.rglob("*") if p.is_file()
    } == expected | {"manifest.json"}
    sources = {}
    for line in (ROOT / "Tests/FWH/exaflow-fwh.sha256").read_text().splitlines():
        checksum, name = line.split("  ", 1)
        assert name not in sources and digest(ROOT / name) == checksum, name
        sources[name] = checksum
    for n in modules:
        assert f"Postprocess/FWH/{n}.py" in sources
        assert (
            digest(ROOT / f"Postprocess/FWH/{n}.py")
            == manifest["files"][f"lib/Postprocess/FWH/{n}.py"]
        )
    for a, b in [
        ("manual.html", "Docs/FWH.html"),
        ("INSTALL.md", "Docs/FWH-install.md"),
        ("install.py", "Tools/fwh_install.py"),
    ]:
        assert b in sources
        assert digest(ROOT / b) == manifest["files"][a]

    def run(*cmd, cwd=temp, error=False):
        r = subprocess.run(
            cmd, env=env, cwd=cwd, timeout=60, text=True, capture_output=True
        )
        assert (r.returncode != 0) == error, (cmd, r.stdout, r.stderr)
        return r.stderr if error else r.stdout

    print(
        run(
            python,
            "-IB",
            "-c",
            "import sys,numpy,h5py;assert sys.prefix!=sys.base_prefix;print(sys.prefix,numpy.__file__,h5py.__file__)",
        )
    )
    target = temp / "installed kit"
    installer = (python, "-IB", source / "install.py", target)
    descriptor = source / "manifest.json"
    saved = descriptor.read_bytes()
    for key, value in (("version", "1.0"), ("format", "EXAFLOW_FWH_V1")):
        descriptor.write_text(json.dumps({**json.loads(saved), key: value}))
        assert "expected ExaFlow FW-H kit 2.0" in run(*installer, error=True)
        assert not target.exists()
    descriptor.write_bytes(saved)
    # A worker in the job directory must not override the installation.
    launch = target / "bin/fwh"
    fixed = target / "examples/fixed"
    run(*installer)
    adjacent = launch.with_name("exaflow_fwh_kernels")
    (fixed / adjacent.name).symlink_to("/bin/false")
    assert "amrex" not in json.loads(run(launch, "--estimate", "job.inputs", cwd=fixed))
    (fixed / adjacent.name).unlink()
    adjacent.symlink_to("/bin/false")
    run(launch, "job.inputs", "failed.csv", cwd=fixed, error=True)
    assert not list(fixed.glob("failed.csv*"))
    adjacent.unlink()
    assert (
        not (target / "bin/fwh-repair").exists()
        and not (target / "lib/Postprocess/FWH/repair.py").exists()
    )
    run(*installer, error=True)
    run(
        target / "bin/fwh",
        "job.inputs",
        "--check-config",
        cwd=target / "examples/fixed",
    )
    run(*installer, "--uninstall")
    assert not target.exists()
    worker = temp / "bound worker"
    worker.write_text("#!/bin/sh\nexit 1\n")
    worker.chmod(0o755)
    run(*installer, "--amrex", worker)
    worker.write_text("#!/bin/sh\nexit 2\n")
    run(launch, "--check-config", "job.inputs", cwd=fixed, error=True)
    worker.unlink()
    run(launch, "--estimate", "job.inputs", cwd=fixed, error=True)
    run(launch, "--numpy", "--check-config", "job.inputs", cwd=fixed)
    run(
        launch,
        "--amrex",
        "/bin/false",
        "--numpy",
        "--estimate",
        "job.inputs",
        cwd=fixed,
        error=True,
    )
    run(*installer, "--uninstall")
    assert not target.exists()
    run(*installer, "--with-repair")
    receipt = json.loads((target / "installed.json").read_text())
    assert set(receipt["files"]) == (expected - {"install.py"}) | {
        "bin/fwh",
        "bin/fwh-replay",
        "bin/fwh-repair",
    }
    for key in expected - {"install.py"}:
        assert digest(target / key) == manifest["files"][key]
    for case, labels in [("fixed", ["box"]), ("rotor", ["fore", "aft", "pair"])]:
        path = Path(shutil.copytree(target / "examples" / case, temp / case))
        replay = json.loads(run(target / "bin/fwh-replay", "fwh.xdmf", cwd=path))
        cli = (target / "bin/fwh", "job.inputs", "result.csv")
        estimate = json.loads(run(*cli, "--estimate", cwd=path))
        assert estimate["status"] == "estimate-only"
        output = run(
            cli[0], path / "job.inputs", path / "result.csv", "--check-config", cwd=temp
        )
        assert "CONFIG_OK" in output
        checked = json.loads(output.splitlines()[0])
        assert Path(checked["input"]) == path / "fwh.xdmf"
        assert Path(checked["observer_file"]) == path / "observers.csv"
        assert not checked["field_payload_checked"]
        assert not list(path.glob("result*"))
        run(*cli, cwd=path)
        out = path / "result.csv"
        record = json.loads((path / "result.csv.json").read_text())
        assert record["metadata"] == replay["metadata"] and record[
            "csv_sha256"
        ] == digest(out)
        for key in (
            "observers",
            "observer_windows",
            "window_groups",
            "frequency_grid",
            "workers_effective",
            "joint_window",
        ):
            assert checked[key] == record[key], key
        assert list(record["windows"]) == labels
        assert (
            checked["windows"] == record["windows"] and record["field_payload_checked"]
        )
        assert (
            record["performance"]["decoded_frames"]
            == replay["metadata"]["committed_count"]
        )
        assert record["performance"]["joint"] == (case == "rotor")
        with out.open() as handle:
            rows = list(csv.DictReader(handle))
        assert {r["estimate"] for r in rows} == set(labels)
        assert {r["domain"] for r in rows} == (
            {"time"} if case == "rotor" else {"time", "frequency"}
        )
        assert max(abs(float(r["real"])) for r in rows) > 0
        run(*cli, cwd=path, error=True)
        assert digest(out) == record["csv_sha256"]
        (path / "observers.csv").unlink()
        run(cli[0], cli[1], "bad.csv", cwd=path, error=True)
        assert not list(path.glob("bad*"))
        print("PASS", case, len(rows), digest(out))
    if args.solver:
        subprocess.run(
            [
                sys.executable,
                "-B",
                ROOT / "Tests/FWH/check_p4_p6.py",
                "--preprocess",
                args.preprocess,
                "--solver",
                args.solver,
            ],
            env=dict(
                os.environ,
                EXAFLOW_FWH_BIN=str(target / "bin"),
                FWH_PACK_BIN=str(args.preprocess.resolve().parent),
            ),
            check=True,
            timeout=180,
        )
    user = target / "keep"
    user.write_text("user file")
    run(*installer, "--uninstall")
    assert list(target.iterdir()) == [user] and user.read_text() == "user file"
    (source / "manual.html").write_text("modified")
    run(*installer, error=True)
    print("PASS isolated install, rejection, uninstall and retained user file")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", required=True, type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--preprocess", type=Path)
    parser.add_argument("--solver", type=Path)
    opts = parser.parse_args()
    if bool(opts.solver) != bool(opts.preprocess):
        parser.error("provide both executables")
    with TemporaryDirectory() as tmp:
        check(opts, Path(tmp))
