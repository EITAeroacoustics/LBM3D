"""Exercise relocated Runtime installs. Switch only a new temporary prefix."""

import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

import numpy as np


def exercise(scratch, main, candidate, les):
    scratch.mkdir()
    p3 = runpy.run_path(str(Path(__file__).resolve().parents[3] / "FWH/check_p3.py"))
    core = p3["CORE"]
    check = runpy.run_path(str(les / "check.py"))
    expected = json.loads((les / "expected.json").read_text())
    active = scratch / "active"
    os.environ.update(
        PATH="/usr/bin:/bin",
        CUDA_VISIBLE_DEVICES="0",
        LBM_GPU_MAP="0",
        AMREX_THE_ARENA_INIT_SIZE="0",
        LBM3D_LAYOUT=str(active / "bin/lbm3d_layout"),
    )
    os.environ.pop("LD_LIBRARY_PATH", None)

    def switch(target):
        link = scratch / "next"
        link.symlink_to(target)
        link.replace(active)
        exe = active / "bin/exaflow"
        assert exe.resolve() == target / "bin/exaflow"
        print("switch", target.name, flush=True)
        return exe

    fw = scratch / "main"
    fw.mkdir()
    switch(main)
    p3["run"](active / "bin/exaflow_preprocess", fw, core["TGV"])

    def solve(label, target, stop, restart=None):
        job = fw / label
        job.mkdir()
        (job / "package").symlink_to(fw / "package")
        cfg = core["BASE"].format(stop=stop) + core["SAVE"].format(checkpoint=3)
        if restart:
            cfg += f"restart.path = {restart}\n"
        p3["run"](switch(target), job, cfg, spec=p3["SPEC"])
        state = job / f"state_{stop}"
        rows = p3["trace"](job)
        assert np.isfinite(rows).all() and set(rows[:, 0]) == set(range(1, stop + 1))
        return state, rows

    origin, reference = solve("reference", main, 6)
    _, first = solve("first", main, 3)
    mid, continued = solve("integrated", candidate, 4, fw / "first/state_3")
    end, series = solve("rollback", main, 6, mid)
    for step, state, rows in [
        (3, fw / "first/state_3", first),
        (4, mid, continued),
        (6, end, series),
    ]:
        np.testing.assert_array_equal(rows, reference[reference[:, 0] <= step])
        if step != 4:
            assert check["digest"](state) == check["digest"](
                origin.parent / f"state_{step}"
            )
    print(
        "main FW-H 3/4/6",
        series.shape,
        hashlib.sha256(series.tobytes()).hexdigest(),
        "AA6",
        check["digest"](end),
        flush=True,
    )

    wall = scratch / "wall"
    wall.mkdir()
    switch(candidate)
    pre = active / "bin/exaflow_preprocess"
    check["run"](
        wall, pre, (active / "share/exaflow/ChannelWMLES/W22/h35.inputs").read_text()
    )
    cfg = (les / "inputs/h35-run.inputs").read_text()

    def run(label, target, stop, restart=None):
        return check["trajectory"](
            wall, switch(target), cfg, label, stop, restart=restart
        )

    original = run("reference", les, 5)
    assert run("odd", les, 3) == expected["h35/odd"]
    assert run("integrated", candidate, 4, "odd_3") == expected["h35/spalding"]
    assert run("rollback", les, 5, "integrated_4") == original
    print("H35 3/4 signed AA5", original, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    exercise(*(Path(s).resolve() for s in sys.argv[1:]))
