"""Verify cross-version V23 readback and the node-to-facet output migration."""

import argparse
from pathlib import Path
import runpy
import shutil
import sys
import xml.etree.ElementTree as ET
from tempfile import TemporaryDirectory

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Core"))
from T75_checkpoint import compare_checkpoints  # noqa: E402


def check_density(folder, archive, center):
    grid = ET.parse(folder / "surface.xdmf").find("Domain/Grid")
    field = grid.find("Attribute[@Name='rho']")
    assert field.attrib["Center"] == center
    count = (
        len(archive["points"])
        if center == "Node"
        else int(grid.find("Topology").attrib["NumberOfElements"])
    )
    item = field.find("DataItem")
    assert (
        item.text.strip() == "surface.h5:/rho"
        and int(item.attrib["Dimensions"]) == count
    )
    rho = archive["rho"][:]
    assert rho.shape == (count,) and np.isfinite(rho).all() and np.min(rho) > 0
    return count


def check(reference, candidate):
    run = runpy.run_path(str(reference / "check.py"))["run"]
    for ranks, writer in enumerate((reference, candidate), 1):
        with TemporaryDirectory() as tmp:
            case = Path(tmp) / "case"
            shutil.copytree(reference / "share/exaflow/NonconvexSTL", case)
            run(
                case,
                writer / "bin/exaflow_preprocess",
                (case / "preprocess.inputs").read_text(),
                3 - ranks,
            )
            traces = []
            for name, prefix in (("old", reference), ("new", candidate)):
                work = case / name
                work.mkdir()
                (work / "package").symlink_to(case / "package")
                cfg = """package.directory = package
fluid.kinematic_viscosity = 0.02
run.max_steps = 2
turbulence.model = smagorinsky
turbulence.cs = 0.1
loads.interval_steps = 1
log.metrics_interval_steps = 1
checkpoint.hdf5_driver = mpio
checkpoint.prefix = state
plane.axis = z
plane.position = 16
"""
                if name == "old":
                    cfg += "surface.density_file = surface.xdmf\nplane.output_file = plane.xdmf\n"
                else:
                    cfg += "surface.output = surface\nplane.output = plane\n"
                log = run(work, prefix / "bin/exaflow", cfg, ranks)
                trace = []
                for tag, n in [
                    ("LBM_COMPOSITE_METRICS", 2),
                    ("LBM_IBM_FLUID_MASS", 2),
                    ("LBM_IBM_LOAD", 2),
                    ("LBM_IBM_MASS", 1),
                ]:
                    rows = [s for s in log.splitlines() if s.startswith(tag + " ")]
                    assert len(rows) == n, (tag, log[-1400:])
                    trace.extend(rows)
                traces.append(trace)
                assert len(list((work / "state_2").glob("AA_*"))) == 4
                assert (work / "state_2/Complete").is_file()
            assert traces[0] == traces[1], list(zip(*traces))
            compare_checkpoints(case / "old/state_2", case / "new/state_2")
            for field in ("plane", "surface"):
                with (
                    h5py.File(case / "old" / f"{field}.h5") as a,
                    h5py.File(case / "new" / f"{field}.h5") as b,
                ):
                    assert {"points", "connectivity", "rho"} <= set(a) == set(b)
                    for k in a:
                        if field == "surface" and k == "rho":
                            nodes = check_density(case / "old", a, "Node")
                            facets = check_density(case / "new", b, "Cell")
                            print(f"rho: {nodes} nodes -> {facets} facets", flush=True)
                            continue
                        assert (
                            a[k].size
                            and a[k].shape == b[k].shape
                            and a[k].dtype == b[k].dtype
                        )
                        assert a[k][:].tobytes() == b[k][:].tobytes(), (field, k)
            print(
                f"PASS {writer.name} {3 - ranks}->{ranks} four levels, metrics, mass, loads, plane, surface geometry",
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    if not __debug__:
        p.error("enable assertions")
    args = p.parse_args()
    check(args.reference.resolve(strict=True), args.candidate.resolve(strict=True))
