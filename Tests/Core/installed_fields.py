"""Replay installed examples with scientific output disabled and enabled."""

import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Benchmarks/TGV3D"))
from rank_gpu import launch_prefix  # noqa: E402

sys.path.insert(0, str(ROOT / "Benchmarks/RefinedSphere3D"))
from block_archive import open_archive, checked_records  # noqa: E402

if not __debug__:
    raise RuntimeError("Verification requires enabled Python assertions")


def replay(prefix, case, work):

    shutil.copytree(prefix / "share/exaflow" / case, work)

    def launch(program, config, check=False, error=None):
        cmd, env = launch_prefix(os.environ, 2, gpu=program == "exaflow", unbound=True)
        cmd.extend(
            [
                str(prefix / "bin" / program),
                "--check-config" if check else "--config",
                config,
            ]
        )
        proc = subprocess.run(
            cmd,
            cwd=work,
            env=dict(env, OMP_NUM_THREADS="2"),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=180,
        )
        if error:
            assert proc.returncode and error in proc.stdout, proc.stdout
        else:
            assert proc.returncode == 0, proc.stdout
        return [
            line
            for line in proc.stdout.splitlines()
            if line.startswith(("LBM_IBM_LOAD ", "LBM_IBM_BODY_LOAD "))
        ]

    launch(
        "exaflow_preprocess",
        "external.inputs" if case == "FixedSTL" else "preprocess.inputs",
    )
    text = (work / "run.inputs").read_text()
    text = re.sub(r"^(plane|surface)\..*\n", "", text, flags=re.M)
    text = text.replace("run.max_steps = 100", "run.max_steps = 2").replace(
        "interval_steps = 10", "interval_steps = 1"
    )
    fields = {
        "plane": "plane.axis = y\nplane.position = 16\n",
        "plane2": "plane2.axis = z\nplane2.position = 16\n",
        "volume": "",
    }
    if case != "UniformFlow":
        fields["surface"] = ""
    cfg = work / "trial.inputs"
    if case == "FixedSTL":
        for name, axes in fields.items():
            cfg.write_text(text + f"\n{name}.output = {name}\n" + axes)
            launch("exaflow", cfg.name, True)
        for extra, reason in [
            *(
                (key + " = old", "unknown or inactive key")
                for key in (
                    "plane.output_file",
                    "plane2.output_file",
                    "volume.output_file",
                    "surface.density_file",
                )
            ),
            *(
                (f"volume.output = old.{ext}", "expected an output prefix")
                for ext in ("vtk", "pvtp", "pvtu", "csv", "h5", "xdmf")
            ),
            ("volume.output = shared\nsurface.output = shared", "shared"),
            ("volume.output = package/data", "package"),
        ]:
            cfg.write_text(text + "\n" + extra + "\n")
            launch("exaflow", cfg.name, True, reason)
        assert not list(work.glob("*.h5")) and not list(work.glob("*.xdmf"))
    reference = None
    for mode in ("off", "on"):
        inputs = (
            text.replace("centerline.csv", mode + ".csv")
            + f"\ncheckpoint.prefix = {mode}\ncheckpoint.hdf5_driver = subfiling\n"
        )
        if mode == "on":
            inputs += "".join(
                f"{key}.output = {key}\n{axes}" for key, axes in fields.items()
            )
        cfg.write_text(inputs)
        launch("exaflow", cfg.name, True)
        assert not list(work.glob("*.h5")) and not list(work.glob("*.xdmf"))
        loads = launch("exaflow", cfg.name)
        if case == "Assembly":
            sys.path.insert(0, str(ROOT / "Tests/Preprocess"))
            from named_bodies import loads as body_loads

            body_loads("\n".join(loads), (1, 2))
        expected = set(fields) if mode == "on" else set()
        for ext in ("h5", "xdmf"):
            assert {p.stem for p in work.glob("*." + ext)} == expected
        assert not list(work.glob("*.tmp"))
        for stem in expected:
            index = ET.parse(work / (stem + ".xdmf"))
            with open_archive(work / (stem + ".h5")) as data:
                items = index.findall(".//DataItem[@Format='HDF']")
                assert items and all(
                    item.text.strip().split(":", 1)[1] in data for item in items
                )
        state = work / (mode + "_2")
        assert (state / "Complete").exists()
        blocks = {
            level.name: [
                hashlib.sha256(record).digest() for _, record in checked_records(level)
            ]
            for level in state.glob("AA_*")
        }
        assert blocks and all(blocks.values())
        if case == "UniformFlow":
            probes = (work / (mode + ".csv")).read_bytes()
            assert len(probes.splitlines()) > 1
        else:
            assert loads
            probes = None
        result = (blocks, loads, probes)
        if reference is not None:
            assert result == reference, case
        reference = result
    print("PASS", case, len(blocks), "levels", len(loads), "load records", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    args = parser.parse_args()
    for case in ("UniformFlow", "FixedSTL", "Assembly"):
        with tempfile.TemporaryDirectory() as tmp:
            replay(args.prefix.resolve(), case, Path(tmp) / case)
