"""Check V20 multiple returns, AA slot ownership and the periodic body impulse ledger."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

from make_l_shape_stl import triangles

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Benchmarks" / "RefinedSphere3D"))
from sphere_test_common import (  # noqa: E402
    RANK_WRAPPER,
    REFINED_CHECK,
    REFINED_LOAD,
    IBM_LOAD,
    eb_solid_volume,
    parse_loads,
    same_loads,
)
from T58_fluid_routing import write_layout  # noqa: E402
from T27_fixed_refinement import run_stream  # noqa: E402


def exercise(root: Path, cpu: Path, gpu: Path) -> None:
    layout = root / "layout"
    write_layout(layout)
    # Same concave geometry in transport-cell units as the T70 corner.
    faces = triangles()
    with (root / "corner.stl").open("wb") as stream:
        stream.write(bytes(80) + struct.pack("<I", len(faces)))
        for face in faces:
            vertices = [
                14 + (value * 2 + (6.11, 6.13, 7.04)[d]) / 4
                for point in face
                for d, value in enumerate(point)
            ]
            stream.write(struct.pack("<12fH", 0, 0, 0, *vertices, 0))
    env = dict(os.environ, OMP_NUM_THREADS="2", LBM_GPU_MAP="0,1,2,3")

    def run(ranks: int, binary: Path, *args: str, device: bool = False) -> str:
        command = ["mpirun", "--bind-to", "none", "-np", str(ranks)]
        if device:
            command += ["python3", str(RANK_WRAPPER)]
        result = subprocess.run(
            [*command, str(binary), *args],
            cwd=root,
            env=env,
            timeout=180,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if result.returncode:
            raise RuntimeError(result.stdout)
        return result.stdout

    for speed in (0.0, 0.02):
        package = root / f"case_{speed}"
        inputs = root / "inputs"
        inputs.write_text(f"""geometry.prob_lo = 0 0 0
geometry.prob_hi = 32 32 32
geometry.is_periodic = 1 1 1
amr.n_cell = 32 32 32
amr.max_level = 0
amr.max_grid_size = 16
amr.blocking_factor = 8
refinement.n_levels = 4
refinement.layout_file = {layout}
case.kind = uniform
case.ux = {speed}
surface.stl_file = {root / "corner.stl"}
package.path = {package}
amrex.the_arena_init_size = 0
""")
        run(2, cpu / "lbm3d_preprocess", str(inputs))
        audit = run(4, cpu / "lbm3d_eb_package_contract", f"package.path={package}")
        if not re.search(r"multiple=[1-9]\d* ", audit):
            raise AssertionError(audit)
        expected = 32**3 - eb_solid_volume(package, layout, 1.0)
        for steps in (2,) if speed == 0 else (1, 2, 10):
            reference = None
            for ranks in (1, 2, 4):
                log_path = root / f"stream_{ranks}.log"
                field_bytes = 4 * 32**3 * 19 * 4
                command = [
                    "mpirun",
                    "--bind-to",
                    "none",
                    "-np",
                    str(ranks),
                    "python3",
                    str(RANK_WRAPPER),
                    str(gpu / "lbm3d_refined_surfel_contract"),
                    str(inputs),
                    "physics.nu=0.02",
                    f"test.steps={steps}",
                ]
                try:
                    code, log, field = run_stream(
                        command,
                        ",".join(str(i) for i in range(ranks)),
                        field_bytes,
                        log_path,
                        180,
                        "LBM_REFINEMENT_FIELD_FIFO",
                    )
                except RuntimeError as error:
                    raise RuntimeError(log_path.read_text()) from error
                check = REFINED_CHECK.search(log)
                if (
                    code
                    or not check
                    or len(field) != field_bytes
                    or log.count("REFINED_SURFEL_LEDGER step=") != steps
                ):
                    raise RuntimeError(log)
                if (
                    abs(float(check[6]) - expected) > 1.0e-9
                    or abs(float(check[7]) - expected) > 1.0e-9 * expected
                ):
                    raise AssertionError("Incorrect periodic EB2 volume or mass")
                loads = parse_loads(log, REFINED_LOAD, steps)
                if speed == 0 and max(abs(x) for row in loads for x in row) > 1.0e-11:
                    raise AssertionError("Unexpected body load at rest")
                if speed > 0 and loads[0][0] <= 0:
                    raise AssertionError("First impulse is not downstream")
                digest = hashlib.sha256(field).hexdigest()
                if reference is None:
                    reference = digest, loads
                elif reference[0] != digest or not same_loads(loads, reference[1]):
                    raise AssertionError(
                        "V20 AA state or loads changed after remapping"
                    )
                print(
                    f"speed={speed} steps={steps} ranks={ranks} sha256={digest} Fx={loads[-1][0]:.12g}",
                    flush=True,
                )
            if steps == 10:
                log = run(
                    2,
                    gpu / "lbm3d",
                    str(inputs),
                    "physics.nu=0.02",
                    "max_step=10",
                    "ibm.load_interval=2",
                    device=True,
                )
                selected = [
                    (int(k), tuple(float(x) for x in (f + "," + t).split(",")))
                    for k, f, t in IBM_LOAD.findall(log)
                ]
                if [k for k, _ in selected] != [2, 4, 6, 8, 10] or not same_loads(
                    [values for _, values in selected], reference[1][1::2]
                ):
                    raise AssertionError(
                        "Sampled solver loads differ from full coarse-step impulses"
                    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu_build", type=Path)
    parser.add_argument("gpu_build", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="lbm3d-eb-gpu-") as location:
        exercise(
            Path(location),
            args.cpu_build.resolve(strict=True),
            args.gpu_build.resolve(strict=True),
        )


if __name__ == "__main__":
    main()
