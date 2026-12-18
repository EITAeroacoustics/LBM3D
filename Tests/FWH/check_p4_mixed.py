"""Read and recover mixed stationary wall and permeable geometry."""

from pathlib import Path
import sys
import tempfile
import subprocess
import shutil
from check_p3 import ROOT, CORE, options, run, read_frames
import numpy as np


def main(preprocess, solver):
    with tempfile.TemporaryDirectory() as tmp:
        w = Path(tmp) / "dual"
        shutil.copytree(ROOT / "Examples/Assembly", w)
        run(preprocess, w, (w / "preprocess.inputs").read_text())
        data = (
            (w / "run.inputs").read_text()
            + "\nsurface_sampling.wall.type = solid\nsurface_sampling.wall.body = lower\n"
        )
        run(
            solver,
            w,
            data + options("2 2 2 30 30 30 1") + CORE["SAVE"].format(checkpoint=1),
            2,
        )
        subprocess.run(
            [
                sys.executable,
                ROOT / "Postprocess/FWH/repair.py",
                w / "state_1",
                "--output",
                w / "prefix",
            ],
            check=True,
        )
        a, b = read_frames(w / "fwh.xdmf")
        [first] = read_frames(w / "prefix.xdmf")
        area = a.surfaces["envelope"]["geometry"]["area"]
        np.testing.assert_array_equal(area, np.ones(6 * 28**2))
        assert (
            set(a.fields) == {"wall", "envelope"}
            and b.step == 2
            and a.step == first.step == 1
        )
        for name, values in a.fields.items():
            for k, x in values.items():
                np.testing.assert_array_equal(x, first.fields[name][k])
        print("PASS P4 mixed authorized prefix")


if __name__ == "__main__":
    main(*(Path(s).resolve() for s in sys.argv[1:]))
