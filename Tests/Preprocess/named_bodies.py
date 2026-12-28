"""Exercise a detached two-STL package, body loads and cross-rank restart."""

import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Benchmarks/RefinedSphere3D"))
from sphere_test_common import parse_vector  # noqa: E402


def run(directory, ranks, binary, config, *, gpu=False, reject=None):
    command = ["mpirun", "--bind-to", "none", "-np", str(ranks)]
    if gpu:
        command += [sys.executable, str(ROOT / "Benchmarks/TGV3D/rank_gpu.py")]
    result = subprocess.run(
        command + [str(binary), "--config", config],
        cwd=directory,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=180,
    )
    if reject:
        if (
            result.returncode
            and re.search(reject, result.stdout)
            and "MPI_ERR_" not in result.stdout
            and (gpu or not (directory / "package/Complete").exists())
        ):
            return
        raise AssertionError(result.stdout)
    if result.returncode:
        raise RuntimeError(result.stdout)
    return result.stdout


def loads(log, steps):
    values = {}
    for step, body, force, torque in re.findall(
        r"LBM_IBM_(?:BODY_)?LOAD step=(\d+)(?: body=(\w+))? force=(\S+) torque=(\S+)",
        log,
    ):
        key = int(step), body
        if key in values:
            raise AssertionError(key)
        values[key] = parse_vector(force) + parse_vector(torque)
    if set(values) != {(s, b) for s in steps for b in ("", "lower", "upper")}:
        raise AssertionError(log)
    for step in steps:
        a, b = values[step, "lower"], values[step, "upper"]
        # The incident flow is +x. Relative to the common center the two
        # y offsets have opposite signs, so swapping body labels must fail.
        if not (a[0] > 0 and b[0] > 0 and a[5] > 0 > b[5]):
            raise AssertionError(values)
        compare(values[step, ""], [x + y for x, y in zip(a, b)])
    return values


def compare(a, b):
    if (
        len(a) != 6
        or len(b) != 6
        or not all(
            math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-11) for x, y in zip(a, b)
        )
    ):
        raise AssertionError((a, b))


def check_missing_source(path, solver, reader):
    from T70_eb_package import copy_transport

    copy_transport(path / "package", path / "transport")
    subprocess.run(
        [reader, "package.path=package", "test.transport=transport", "test.body_gap=1"],
        cwd=path,
        timeout=60,
        check=True,
    )
    inputs = (path / "run.inputs").read_text().replace("= package", "= transport.out")
    (path / "gap.inputs").write_text(inputs)
    run(
        path,
        2,
        solver,
        "gap.inputs",
        gpu=True,
        reject=r"IBM body loads step=0 rank=[01]: EB2 source outside named body supports",
    )


def main(pre, solver, reader=None):
    with TemporaryDirectory() as temp:
        path = Path(temp) / "example"
        shutil.copytree(ROOT / "Examples/Assembly", path)
        config = (path / "preprocess.inputs").read_text()
        (path / "invalid.inputs").write_text(config.replace("-1.5", "1.5"))
        run(path, 1, pre, "invalid.inputs", reject="Overlapping finest-level")
        run(path, 2, pre, "preprocess.inputs")
        (path / "preprocess.inputs").unlink()
        for file in path.glob("*.stl"):
            file.unlink()
        inputs = (path / "run.inputs").read_text()
        (path / "save.inputs").write_text(
            inputs
            + "checkpoint.prefix = state\ncheckpoint.interval = 1\ncheckpoint.hdf5_driver = auto\n"
        )
        (path / "resume.inputs").write_text(inputs + "restart.path = state_1\n")
        reference = loads(run(path, 1, solver, "save.inputs", gpu=True), [1, 2])
        for ranks, file, steps in [
            (2, "run.inputs", [1, 2]),
            (4, "run.inputs", [1, 2]),
            (4, "resume.inputs", [2]),
        ]:
            for key, value in loads(
                run(path, ranks, solver, file, gpu=True), steps
            ).items():
                compare(reference[key], value)
        print("Named EB2 bodies, loads and restart passed", reference)
        if reader:
            check_missing_source(path, solver, reader)


if __name__ == "__main__":
    main(*(Path(arg).resolve() for arg in sys.argv[1:]))
