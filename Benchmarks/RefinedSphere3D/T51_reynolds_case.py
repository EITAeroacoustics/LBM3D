"""Prepare Re=100 or Re=300 validation inputs from a completed Re=250 grid case."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from T34_sparse_sphere_bits import input_path, manifest_geometry, sha256_file
from generate_domain_sensitivity_cases import replace_setting
from sphere_test_common import binary_stl_solid_volume


MANIFEST_KEYS = (
    "coverage_mode",
    "l5_block_edge",
    "support_buffer_cells",
    "package_version_requested",
    "prob_lo",
    "prob_hi",
    "base_cells",
    "sphere_center",
    "sphere_radius",
    "sphere_diameter",
    "sphere_subdivisions",
    "stl_file_sha256",
    "speed",
    "x_min_sponge_thickness_cells",
    "x_max_sponge_thickness_cells",
    "periodic",
    "coarse_width",
    "finest_cell_width",
    "level_count",
    "level_cells",
    "level_boxes",
    "weighted_cell_updates_per_coarse_step",
)


def prepare(source: Path, output: Path, reynolds: int) -> dict:
    if reynolds not in (100, 300):
        raise ValueError("Only the frozen Re=100 and Re=300 protocols are supported")
    source = source.resolve(strict=True)
    inputs = source / "inputs"
    layout = source / "refinement_layout.txt"
    source_manifest_path = source / "manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text())
    source_text = inputs.read_text()
    package = input_path(source_text, "package.path", inputs)
    source_stl = input_path(source_text, "surface.stl_file", inputs)
    binary_stl_solid_volume(source_stl)
    _, viscosity = manifest_geometry(source_manifest_path, source_text, inputs, layout)
    if (
        source_manifest["reynolds"] != 250
        or abs(viscosity - 0.0048) > 1.0e-15
        or source_manifest["wake_perturbation_amplitude"] != 0.01
        or source_manifest["stl_file_sha256"] != sha256_file(source_stl)
        or (package / "Complete").read_text().strip() != "LBM3D_CASE_V23"
    ):
        raise ValueError("Source must be a completed binary-STL V23 Re=250 L5 case")

    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    new_layout = output / "refinement_layout.txt"
    new_stl = output / "sphere.stl"
    shutil.copyfile(layout, new_layout)
    shutil.copyfile(source_stl, new_stl)
    new_package = output / "package" if reynolds == 100 else package
    new_text = replace_setting(source_text, "refinement.layout_file", str(new_layout))
    new_text = replace_setting(new_text, "surface.stl_file", str(new_stl))
    new_text = replace_setting(new_text, "package.path", str(new_package))
    if reynolds == 100:
        new_text = replace_setting(new_text, "sphere.wake_perturbation_amplitude", "0")
    new_inputs = output / "inputs"
    new_inputs.write_text(new_text)
    manifest = {key: source_manifest[key] for key in MANIFEST_KEYS}
    manifest.update(
        status="prepared_not_run",
        variant=f"re{reynolds}_validation",
        reynolds=reynolds,
        runtime_viscosity_required=(
            source_manifest["speed"] * source_manifest["sphere_diameter"] / reynolds
        ),
        wake_perturbation_amplitude=0.0 if reynolds == 100 else 0.01,
        layout_sha256=sha256_file(new_layout),
        stl_file_sha256=sha256_file(new_stl),
        input_sha256=sha256_file(new_inputs),
        source_case=str(source),
        source_manifest_sha256=sha256_file(source_manifest_path),
        source_package_header_sha256=sha256_file(package / "Header"),
        package_preprocess_required=reynolds == 100,
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    manifest_geometry(output / "manifest.json", new_text, new_inputs, new_layout)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_case", type=Path)
    parser.add_argument("output_case", type=Path)
    parser.add_argument("--reynolds", type=int, choices=(100, 300), required=True)
    args = parser.parse_args()
    report = prepare(args.source_case, args.output_case, args.reynolds)
    print(
        f"Prepared Re={report['reynolds']} case at {args.output_case}; "
        f"preprocess required: {report['package_preprocess_required']}"
    )


if __name__ == "__main__":
    main()
