"""Exercise a relocated P4 companion using the installed production binaries."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Benchmarks/TGV3D"))
from rank_gpu import single_gpu_env  # noqa: E402


def run(directory, *args, reject=None, gpu=False):
    env = dict(os.environ, OMP_NUM_THREADS="1")
    if gpu:
        env = single_gpu_env(env)
    result = subprocess.run(
        args, cwd=directory, env=env, capture_output=True, text=True, timeout=120
    )
    if reject:
        assert result.returncode and reject in result.stderr, result.stderr
    elif result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    return result


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(runtime, temp):
    python = sys.executable
    tools = temp / "kit"
    pack = [python, "-B", ROOT / "Tools/package_fwh_p4.py", runtime, tools]
    run(temp, *pack)
    run(temp, *pack, reject="FileExistsError")
    kit = tools.rename(temp / "moved kit")
    run(kit, "sha256sum", "-c", "SHA256SUMS")
    assert {p.name for p in kit.iterdir()} == {
        "Single",
        "Dual",
        "Mixed",
        "README.md",
        "SHA256SUMS",
        "repair.py",
        "replay.py",
        "subfiles.py",
    }

    def replay(work, name):
        result = run(work, python, "-B", kit / "replay.py", name + ".xdmf")
        assert "Integrity: P4_ROWS_2" in result.stderr
        return json.loads(result.stdout)

    for case in ("Single", "Dual", "Mixed"):
        w = kit / case
        pre = runtime / "bin/exaflow_preprocess"
        solver = runtime / "bin/exaflow"
        run(w, pre, "--config", "preprocess.inputs")
        run(w, solver, "--check-config", "run.inputs", gpu=True)
        assert not list(w.glob("fwh.*"))
        run(w, solver, "--config", "run.inputs", gpu=True)
        info = replay(w, "fwh")
        bodies = (
            {"solid": "fixed_body"}
            if case == "Single"
            else {"lower": "lower", "upper": "upper"}
        )
        if case == "Mixed":
            bodies["envelope"] = ""
        assert {k: v["body_id"] for k, v in info["surfaces"].items()} == bodies
        assert (info["first_step"], info["last_step"]) == (1, 2)
        if case == "Mixed":
            before = {p.name: digest(p) for p in w.glob("fwh.*")}
            repair = [python, "-B", kit / "repair.py", "state_1", "--output", "prefix"]
            run(w, *repair)
            short = replay(w, "prefix")
            assert short["last_step"] == 1 and short["surfaces"] == info["surfaces"]
            assert short["samples"] * 2 == info["samples"]
            run(w, *repair, reject="output exists")
            assert before == {p.name: digest(p) for p in w.glob("fwh.*")}
        print(case, info["samples"], info["sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    if not __debug__:
        parser.error("enable assertions")
    with tempfile.TemporaryDirectory() as tmp:
        verify(parser.parse_args().runtime.resolve(), Path(tmp))
    print("PASS P4 delivery")
