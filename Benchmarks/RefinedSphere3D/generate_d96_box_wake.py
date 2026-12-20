"""Build the D96 Re=250 six-face sponge case using physical bounding boxes."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re
from shutil import copyfile

from sphere_layout_reference import Box
from T33_sparse_sphere import input_text
from T34_sparse_sphere_bits import D96_BOX_LAYOUT_SHA256
from sphere_test_common import eb_bounds_index, eb_sponge_faces, write_sphere_stl

# Physical half-open bounds. Each downstream extension adjoins the sphere box.
REGIONS: tuple[tuple[Box, ...], ...] = (
    ((72, 72, 72, 120, 120, 120), (120, 80, 80, 240, 112, 112)),
    ((80, 80, 80, 112, 112, 112), (112, 84, 84, 180, 108, 108)),
    ((84, 84, 84, 108, 108, 108), (108, 88, 88, 132, 104, 104)),
    ((88, 88, 88, 104, 104, 104),),
)
FACES = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")
L0_CELLS = (192, 96, 96)
SPONGE_WIDTH = 12


def sponge_settings() -> str:
    return "".join(
        f"sponge.{face}.thickness_cells = {SPONGE_WIDTH}\n"
        f"sponge.{face}.maximum_strength = 0.15\n"
        for face in FACES
    )


def d96_package_layout(package: Path) -> list[list[Box]]:
    """Verify the T76 fixture from the published V24 package alone."""
    if (package / "Complete").read_text().strip() != "LBM3D_CASE_V24":
        raise ValueError("Incomplete V24 package")
    header = (package / "Header").read_text().splitlines()
    bounds = eb_bounds_index(header)
    expected = "amr.n_cell = " + " ".join(map(str, L0_CELLS)) + "\n"
    eb_sponge_faces(header, expected + sponge_settings())
    if (
        tuple(map(int, header[2].split())) != (2, 3, 4, 4, 4, 4)
        or tuple(map(float, header[5].split())) != (1, 0.1, 0, 0)
        or header[6].split()[2] != "4"
        or tuple(map(float, header[bounds].split())) != (0, 384, 0, 192, 0, 192)
    ):
        raise ValueError("Unexpected D96 physical domain, boundary or EB2 settings")

    # AMReX stores inclusive cell indices. Recreate the reviewed half-open
    # layout signature in box-ID order without requiring the source layout.
    levels = []
    groups = [
        i for i, line in enumerate(header) if re.fullmatch(r"\(\d+ 0", line.strip())
    ]
    if len(groups) != 5:
        raise ValueError("Expected five D96 BoxArrays")
    for level, start in enumerate(groups):
        count = int(header[start].strip()[1:].split()[0])
        end = start + 1 + count
        if (
            end >= len(header)
            or header[end].strip() != ")"
            or (level == 0 and header[end + 1 : end + 3] != ["0", "4"])
            or (level > 0 and header[start - 2] != "2")
            or (level == 4 and header[end + 1 :] != ["4", "1"])
        ):
            raise ValueError("Unexpected D96 hierarchy or BoxArray size")
        boxes = []
        for line in header[start + 1 : end]:
            limits = tuple(map(int, re.findall(r"-?\d+", line)))
            if limits[6:] != (0, 0, 0):
                raise ValueError("Invalid AMReX cell box")
            boxes.append((*limits[:3], *(v + 1 for v in limits[3:6])))
        levels.append(boxes)
    lines = ["LBM3D_REFINEMENT_LAYOUT_V1", f"5 {sum(map(len, levels))}"]
    for level, boxes in enumerate(levels):
        lines.extend(f"{level} {' '.join(map(str, box))}" for box in boxes)
    if (
        hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()
        != D96_BOX_LAYOUT_SHA256
    ):
        raise ValueError("Package box IDs disagree with the D96 layout")
    return levels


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
boundary.x_min.velocity = 0.1 0 0
boundary.x_max.type = density_outlet
boundary.x_max.density = 1
boundary.y_min.type = far_field
boundary.y_min.velocity = 0.1 0 0
boundary.y_min.density = 1
boundary.y_max.type = far_field
boundary.y_max.velocity = 0.1 0 0
boundary.y_max.density = 1
boundary.z_min.type = far_field
boundary.z_min.velocity = 0.1 0 0
boundary.z_min.density = 1
boundary.z_max.type = far_field
boundary.z_max.velocity = 0.1 0 0
boundary.z_max.density = 1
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
    (output / ("preprocess.inputs" if tagged else "inputs")).write_text(
        text + sponge_settings()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tagged", action="store_true")
    args = parser.parse_args()
    generate(args.output, args.tagged)
