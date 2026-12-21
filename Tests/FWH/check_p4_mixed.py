"""Read and recover mixed stationary wall and permeable geometry."""

from pathlib import Path
import sys
import tempfile
import subprocess
import shutil
from check_p3 import ROOT, CORE, options, run, read_frames
import numpy as np


def main(preprocess, solver):
    if not __debug__:
        raise RuntimeError("Verification requires enabled Python assertions")
    with tempfile.TemporaryDirectory() as tmp:
        w = Path(tmp) / "dual"
        shutil.copytree(ROOT / "Examples/Assembly", w)
        run(preprocess, w, (w / "preprocess.inputs").read_text())
        base = (w / "run.inputs").read_text() + "\n"
        legacy = "surface_sampling.wall.body = lower\n"
        short = "surface_sampling.bodies = lower\n"
        box = options("2 2 2 30 30 30 1")
        for extra, reason in [
            (
                "surface_sampling.bodies = lower lower",
                "duplicate surface_sampling body",
            ),
            ("surface_sampling.bodies = envelope", "sampling surface name conflict"),
            ("surface_sampling.bodies = bad/name", "invalid sampling body"),
            (legacy, "use surface_sampling.bodies"),
            ("surface_sampling.bodies = phantom", "unknown body"),
        ]:
            run(solver, w, base + box + extra + "\n", check=True, reject=reason)
            assert not list(w.glob("fwh.*"))
        data = base + short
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
            set(a.fields) == {"lower", "envelope"}
            and b.step == 2
            and a.step == first.step == 1
        )
        for name, values in a.fields.items():
            for k, x in values.items():
                np.testing.assert_array_equal(x, first.fields[name][k])

        # An alias must survive restart. Changing identity must fail before publication.
        def restart(parent, folder, config, reject=None):
            child = w / folder
            child.mkdir()
            (child / "package").symlink_to(w / "package")
            text = base + box + config + f"restart.path = {parent}/state_1\n"
            run(solver, child, text, reject=reject)
            if reject:
                assert not list(child.glob("fwh*"))
                return
            for old, new in zip(
                read_frames(parent / "fwh.xdmf"),
                read_frames(child / "fwh.xdmf"),
                strict=True,
            ):
                assert old.step == new.step and old.fields.keys() == new.fields.keys()
                for key in old.fields:
                    for field, x in old.fields[key].items():
                        np.testing.assert_array_equal(x, new.fields[key][field])

        restart(
            w, "renamed", "surface_sampling.bodies = upper\n", "original surface names"
        )
        restart(w, "named", short)
        fresh = w / "fresh"
        fresh.mkdir()
        (fresh / "package").symlink_to(w / "package")
        run(solver, fresh, (ROOT / "Examples/FWH/Mixed.inputs").read_text(), 2)
        first = next(read_frames(fresh / "fwh.xdmf"))
        assert set(first.fields) == {"upper", "lower", "envelope"}
        for name in ("lower", "upper"):
            assert first.surfaces[name]["attributes"]["body_id"] == name
        for k, x in first.fields["lower"].items():
            np.testing.assert_array_equal(x, a.fields["lower"][k])
        restart(fresh, "reordered", "surface_sampling.bodies = upper lower\n")
        restart(
            fresh,
            "explicit",
            "surface_sampling.lower.body = lower\nsurface_sampling.upper.body = upper\n",
            "use surface_sampling.bodies",
        )
        print("PASS mixed authorized prefix, alias protection and 2->1 restart")


if __name__ == "__main__":
    main(*(Path(s).resolve() for s in sys.argv[1:]))
