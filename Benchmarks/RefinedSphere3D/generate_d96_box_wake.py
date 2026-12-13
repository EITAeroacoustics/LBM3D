"""Build the D96 Re=250 six-face sponge case using physical bounding boxes."""

from __future__ import annotations

import argparse
from pathlib import Path

from shutil import copyfile

from sphere_layout_reference import Box
from T33_sparse_sphere import input_text
from sphere_test_common import write_sphere_stl

# Physical half-open bounds. Each downstream extension adjoins the sphere box.
REGIONS: tuple[tuple[Box, ...], ...] = (
    ((72, 72, 72, 120, 120, 120), (120, 80, 80, 240, 112, 112)),
    ((80, 80, 80, 112, 112, 112), (112, 84, 84, 180, 108, 108)),
    ((84, 84, 84, 108, 108, 108), (108, 88, 88, 132, 104, 104)),
    ((88, 88, 88, 104, 104, 104),),
)
FACES = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")


def region_input(output: Path) -> str:
    write_sphere_stl(output / "sphere.stl", (96.0, 96.0, 96.0), 6.0, 5)
    text = """case.type = sphere_static
package.directory = package
domain.lower_corner = 0 0 0
domain.upper_corner = 384 192 192
grid.cell_counts = 192 96 96
grid.max_block_size_cells = 32
grid.blocking_factors = 2 2 2
initial.velocity = 0.1 0 0
initial.wake_perturbation_amplitude = 0.01
sphere.center = 96 96 96
sphere.radius = 6
surface.stl_file = sphere.stl
surface.eb_subdivisions = 4
boundary.x_min.type = velocity_inlet
boundary.x_max.type = density_outlet
boundary.y_min.type = far_field
boundary.y_max.type = far_field
boundary.z_min.type = far_field
boundary.z_max.type = far_field
boundary.reference_density = 1
refinement.mode = regions
refinement.coarsen_solid_interior = false
refinement.layout_output = tagged.txt
"""
    for level, regions in enumerate(REGIONS, 1):
        for label, region in zip(("body", "wake"), regions):
            prefix = f"refinement.{label}{level}"
            text += f"{prefix}.level = {level}\n"
            text += f"{prefix}.lower_corner = {' '.join(map(str, region[:3]))}\n"
            text += f"{prefix}.upper_corner = {' '.join(map(str, region[3:]))}\n"
    return text


def generate(output: Path, tagged: bool = False) -> None:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if tagged:
        text = region_input(output)
    else:
        # Preserve the exact block order used in the T34 manifest.
        layout = output / "refinement_layout.txt"
        copyfile(Path(__file__).with_name("sphere_d96_box_layout.txt"), layout)
        text = input_text(
            output / "package",
            layout,
            5,
            level_count=1 + len(REGIONS),
            side_far_field=True,
        )
    for face in FACES:
        text += f"sponge.{face}.thickness_cells = 12\nsponge.{face}.maximum_strength = 0.15\n"
    (output / ("preprocess.inputs" if tagged else "inputs")).write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tagged", action="store_true")
    args = parser.parse_args()
    generate(args.output, args.tagged)
