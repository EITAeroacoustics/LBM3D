"""Installed solver smoke selection. Requires no external region runtime."""

import argparse
import shutil
import tempfile
from pathlib import Path

import numpy as np

from check_c3 import check
from check_p3 import CORE, SPEC, ROOT, read_frames, run, trace


def fixed(w, exe, prep):
    p = w / "box"
    p.mkdir()
    run(prep, p, CORE["TGV"])

    def solve(name, steps, spec=SPEC, extra="", n=1):
        d = p / name
        d.mkdir()
        (d / "package").symlink_to(p / "package")
        log = run(exe, d, CORE["BASE"].format(stop=steps) + extra, n, spec)
        if spec is None:
            assert "FWH_PLAN" not in log and not list(d.glob("fwh.*"))
        else:
            return trace(d)

    solve("off", 2, None)
    print("PASS off")
    solve("first", 4, extra=CORE["SAVE"].format(checkpoint=3))
    a = solve("child", 6, extra=f"restart.path = {p}/first/state_3\n", n=2)
    b = solve("full", 6)
    np.testing.assert_array_equal(a, b)
    assert [f.row for f in read_frames(p / "child/fwh.xdmf") if f.segment_start] == [
        0,
        3,
    ]
    print("PASS box 1->2 restart at 3 through 6")
    d = w / "assembly"
    shutil.copytree(ROOT / "Examples/Assembly", d)
    run(prep, d, (d / "preprocess.inputs").read_text())
    inp = (
        (d / "run.inputs").read_text()
        + """
    surface_sampling.output = fwh
    surface_sampling.interval_steps = 1
    surface_sampling.wall.type = solid
    surface_sampling.wall.body = lower
    surface_sampling.top.type = solid
    surface_sampling.top.body = upper
    """
    )
    for b, msg in [
        ("lower", "duplicate surface_sampling body"),
        ("missing", "unknown body"),
    ]:
        run(exe, d, inp.replace("= upper", "= " + b), check=True, reject=msg)
        assert not list(d.glob("fwh.*"))
    run(exe, d, inp + CORE["SAVE"].format(checkpoint=1), 2)
    child = d / "restart"
    child.mkdir()
    (child / "package").symlink_to(d / "package")
    run(exe, child, inp + f"restart.path = {d}/state_1\n")
    steps = []
    for a, b in zip(
        read_frames(d / "fwh.xdmf"), read_frames(child / "fwh.xdmf"), strict=True
    ):
        assert a.step == b.step
        steps.append(a.step)
        for k in a.fields:
            for field, x in a.fields[k].items():
                np.testing.assert_array_equal(x, b.fields[k][field])
    assert steps == [1, 2]
    print("PASS two fixed walls 2->1 restart, duplicate/missing rejected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("preprocess", "solver", "owner"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("enable assertions")
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        solver = args.solver.resolve()
        prep = args.preprocess.resolve()
        for name in ("fwh_region_case", "fwh_joint_case"):
            assert not (solver.parent / name).exists()
        fixed(root, solver, prep)
        (root / "region").mkdir()
        check(root / "region", prep, solver, args.owner.resolve())
