"""Create and read back the SI06 EB2 sphere using existing CPU contracts."""

import argparse
import os
from pathlib import Path
import subprocess

from Benchmarks.RefinedSphere3D.sphere_test_common import write_sphere_stl


INPUTS = """geometry.prob_lo = 0 0 0
geometry.prob_hi = {domain}
geometry.is_periodic = 1 1 1
amr.n_cell = {base}
amr.max_level = 0
amr.blocking_factor = 2
amr.max_grid_size = {size}
refinement.n_levels = 2
refinement.layout_file = layout
case.kind = uniform
surface.stl_file = sphere.stl
surface.eb_subdivisions = 2
package.path = sphere
"""
LAYOUT = """LBM3D_REFINEMENT_LAYOUT_V1
2 2
0 0 0 0 {base}
1 {fine}
"""


def generate(build, output, scale=1):
    build = build.resolve(strict=True)
    output.mkdir(parents=True, exist_ok=False)

    def scaled(*coords):
        return " ".join(str(x * scale) for x in coords)

    # Keep the same triangulation under geometric similarity.
    center = (24 * scale, 48 * scale, 48 * scale)
    write_sphere_stl(output / "sphere.stl", center, 12.0 * scale, 4)
    base = scaled(24, 48, 48)
    (output / "inputs").write_text(
        INPUTS.format(domain=scaled(48, 96, 96), base=base, size=48 * scale)
    )
    (output / "layout").write_text(
        LAYOUT.format(base=base, fine=scaled(4, 24, 24, 44, 72, 72))
    )
    for name, arg in (("preprocess", "inputs"), ("eb_package", "package.path=sphere")):
        command = [build / f"lbm3d_{name}_contract", arg]
        with (output / (name + ".log")).open("x") as log:
            subprocess.run(
                command,
                cwd=output,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
    print(output / "sphere")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scale", type=int, choices=(1, 2, 3), default=1)
    generate(**vars(parser.parse_args()))
