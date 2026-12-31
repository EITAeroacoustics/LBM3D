"""Run the stationary wall zero-signal check with the acoustic module."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from check_p4 import ROOT, main

if not __debug__:
    raise RuntimeError("Verification requires enabled Python assertions")


def zero_signal(w):
    (w / "obs.csv").write_text("id,x,y,z\nnear,22,16,16\n")
    cfg = w / "fwh.inputs"
    cfg.write_text(
        f"reference.velocity = 0 0 0\ninput.file = {w}/fwh.xdmf\nobserver.file = {w}/obs.csv\nestimate.wall.surfaces = wall\nfrequency.bins = 1\n"
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "Postprocess.FWH.acoustic",
            cfg,
            w / "pressure.csv",
        ],
        cwd=ROOT,
        check=True,
    )
    with (w / "pressure.csv").open() as source:
        rows = list(csv.DictReader(source))
    assert {x["domain"] for x in rows} == {"time", "frequency"}
    assert max(abs(complex(float(x["real"]), float(x["imag"]))) for x in rows) < 1e-7


def verify(work):
    zero_signal(work)
    commands = Path(os.environ["EXAFLOW_FWH_BIN"]).resolve()

    def run(name, *args, fail=False, path=None):
        p = subprocess.run(
            [commands / name, *args],
            cwd=work,
            env=dict(
                HOME=str(work),  # Open MPI needs HOME when fwh-repair runs the packer.
                PATH=path
                or os.pathsep.join([os.environ["FWH_PACK_BIN"], "/usr/bin", "/bin"]),
                OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="1",
            ),
            text=True,
            capture_output=True,
            timeout=45,
        )
        assert (p.returncode != 0) == fail, (p.stdout, p.stderr)
        return p

    reference = json.loads(run("fwh-replay", "fwh.xdmf").stdout)
    assert reference["last_step"] == 10
    (work / "fwh.xdmf").unlink()
    missing = run(
        "fwh-repair", "state_10", "--output", "recovered", fail=True, path=str(work)
    )
    assert "exaflow_fwh_pack" in missing.stderr and "PATH" in missing.stderr
    assert not list(work.glob("recovered*"))
    run("fwh-repair", "state_10", "--output", "recovered")
    restored = run("fwh-replay", "recovered.xdmf")
    assert json.loads(restored.stdout) == reference
    assert "P4_ROWS_2" in restored.stderr
    cfg = work / "recovered.inputs"
    cfg.write_text(
        (work / "fwh.inputs").read_text().replace("fwh.xdmf", "recovered.xdmf")
    )
    run("fwh", cfg, "recovered.csv")
    assert (work / "pressure.csv").read_bytes() == (work / "recovered.csv").read_bytes()
    run("fwh-repair", "state_10", "--output", "recovered", fail=True)
    assert json.loads(run("fwh-replay", "recovered.xdmf").stdout) == reference
    marker = work / "state_10/Complete"
    marker.rename(work / "saved-marker")
    run("fwh-repair", "state_10", "--output", "missing", fail=True)
    assert not list(work.glob("missing.*"))
    print("PASS installed recovery", reference["sha256"], reference["samples"])


if __name__ == "__main__":
    main(verify if os.environ.get("EXAFLOW_FWH_BIN") else zero_signal)
