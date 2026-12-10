"""Exercise L5 support auditing without a GPU or AMReX package writer."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from T41_l5_package_support import (  # noqa: E402
    audit,
    check_layout,
    contract_required_blocks,
    covered_blocks,
    required_blocks,
    surfel_contract_centers,
)


LEVELS = [
    [(0, 0, 0, 32, 32, 32)],
    [(16, 16, 16, 48, 48, 48)],
    [(48, 48, 48, 80, 80, 80)],
    [(112, 112, 112, 144, 144, 144)],
    [(240, 240, 240, 272, 272, 272)],
    [(496, 496, 496, 528, 528, 528)],
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_package(root: Path) -> tuple[Path, Path]:
    package = root / "package"
    package.mkdir()
    layout = root / "refinement_layout.txt"
    lines = ["LBM3D_REFINEMENT_LAYOUT_V1", "6 6"]
    for level, boxes in enumerate(LEVELS):
        for box in boxes:
            lines.append(f"{level} {' '.join(map(str, box))}")
    layout.write_text("\n".join(lines) + "\n")
    inputs = root / "inputs"
    inputs.write_text(
        "\n".join(
            (
                "geometry.prob_lo = 0 0 0",
                "geometry.prob_hi = 32 32 32",
                "geometry.is_periodic = 0 1 1",
                "amr.n_cell = 32 32 32",
                "refinement.n_levels = 6",
                f"refinement.layout_file = {layout}",
                "case.kind = sphere_static",
                "sphere.radius = 0.25",
                "sphere.subdivisions = 5",
                "sphere.center_x = 16",
                "sphere.center_y = 16",
                "sphere.center_z = 16",
                "sphere.ux = 0.1",
                "sphere.inlet_outlet = 1",
                "sponge.x_min.thickness_cells = 4",
                "sponge.x_max.thickness_cells = 4",
                "sphere.wake_perturbation_amplitude = 0.01",
                f"package.path = {package}",
                "",
            )
        )
    )
    (package / "Complete").write_text("LBM3D_CASE_V17\n")
    (package / "Header").write_text(
        "\n".join(
            (
                "LBM3D_CASE_V17",
                "dimensionless",
                "2 3 0 0 0 0",
                "0 0 0",
                "1 0.1 0 0 1",
                "0 0",
                "1 2",
                "((0,0,0) (3,31,31) (0,0,0)) 0 0 0.15",
                "((28,0,0) (31,31,31) (0,0,0)) 0 1 0.15",
                "0 32 0 32 0 32",
                "2 32 2 32 2 32",
                "synthetic boxes and mapping",
                "5",
                "1",
                "",
            )
        )
    )
    for level in range(6):
        directory = package / f"Level{level}" / "Surfels"
        directory.mkdir(parents=True)
        record = "LBM3D_SURFELS_V2 0 0 0\n"
        if level == 5:
            record = "\n".join(
                (
                    "LBM3D_SURFELS_V2 0 1 1",
                    "512 512 512 0.0000152587890625 16 16 16",
                    "0 512 512 512 1 16 16 16 1 0 0 1 1",
                    "512 512 512 0.0000152587890625 16 16 16",
                    "",
                )
            )
        (directory / "Box_0").write_text(record)
    transport = package / "ReflectedTransport" / "Level_5"
    transport.mkdir(parents=True)
    (transport / "Box_0").write_text(
        "\n".join(
            (
                "LBM3D_REFLECTED_TRANSPORT_V1 dimensionless 5 0 "
                "496 496 496 528 528 528 0.03125 0.03125 0.03125 1 1",
                "S 512 512 512 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1",
                "T 512 512 512 2 0 0 0 0",
                "G 512 512 512 0 0 0 1",
                "N 511 512 512 0 0 0",
                "",
            )
        )
    )
    manifest = {
        "status": "static_candidate_only",
        "layout_sha256": sha256_file(layout),
        "input_sha256": sha256_file(inputs),
        "l5_block_edge": 4,
        "support_buffer_cells": 2,
        "sphere_subdivisions": 5,
        "finest_cell_width": 0.03125,
        "level_cells": [32**3] * 6,
        "level_boxes": [1] * 6,
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    return package, layout


class L5SupportTest(unittest.TestCase):
    def test_v17_sponge_header_is_audited(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            package, layout = write_package(Path(directory))
            inputs = Path(directory) / "inputs"
            inputs.write_text(
                inputs.read_text().replace(
                    "sponge.x_max.thickness_cells = 4",
                    "sponge.x_max.thickness_cells = 2",
                )
            )
            manifest_path = Path(directory) / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["input_sha256"] = sha256_file(inputs)
            manifest_path.write_text(json.dumps(manifest))
            header_path = package / "Header"
            header = header_path.read_text().replace(
                "((28,0,0) (31,31,31) (0,0,0))",
                "((30,0,0) (31,31,31) (0,0,0))",
            )
            header_path.write_text(header)
            result = audit(package, layout, 4)
            self.assertEqual(result["package_version"], "LBM3D_CASE_V17")
            header_path.write_text(header.replace("1 2", "1 1", 1))
            with self.assertRaisesRegex(ValueError, "Header disagrees"):
                audit(package, layout, 4)

    def test_completed_synthetic_records_are_audited(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            package, layout = write_package(Path(directory))
            result = audit(package, layout, 4)
            self.assertEqual(result["status"], "l5_support_verified")
            self.assertEqual(
                result["effective_lower_level_cut_cells"],
                {f"L{level}": 0 for level in range(5)},
            )
            self.assertEqual(result["support_records"]["sources"], 1)
            self.assertEqual(result["support_records"]["targets"], 1)
            self.assertEqual(
                result["l5_sampled_ray_thickness"]["missing_surface_rays"], 0
            )

    def test_missing_zero_record_box_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            package, layout = write_package(Path(directory))
            (package / "ReflectedTransport" / "Level_5" / "Box_0").unlink()
            with self.assertRaisesRegex(ValueError, "Incomplete L5 transport"):
                audit(package, layout, 4)

    def test_prepared_sensitivity_manifest_is_audited(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            package, layout = write_package(Path(directory))
            manifest_path = Path(directory) / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["status"] = "prepared_not_run"
            manifest_path.write_text(json.dumps(manifest))
            self.assertEqual(audit(package, layout, 4)["status"], "l5_support_verified")

    def test_lower_effective_cut_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            package, layout = write_package(Path(directory))
            (package / "Level4" / "Surfels" / "Box_0").write_text(
                "LBM3D_SURFELS_V2 0 1 0\n256 256 256 0.0001 16 16 16\n"
            )
            with self.assertRaisesRegex(ValueError, "coarser effective cell"):
                audit(package, layout, 4)

    def test_target_without_two_cell_buffer_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            package, layout = write_package(Path(directory))
            record = package / "ReflectedTransport" / "Level_5" / "Box_0"
            record.write_text(
                record.read_text().replace("T 512 512 512 2", "T 526 512 512 2")
            )
            with self.assertRaisesRegex(ValueError, "two-cell buffer"):
                audit(package, layout, 4)

    def test_solver_contract_keeps_target_valid_without_extra_target_buffer(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            package, layout = write_package(Path(directory))
            record = package / "ReflectedTransport" / "Level_5" / "Box_0"
            record.write_text(
                record.read_text().replace("T 512 512 512 2", "T 526 512 512 2")
            )
            manifest_path = Path(directory) / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["coverage_mode"] = "solver_contract"
            manifest_path.write_text(json.dumps(manifest))
            report = audit(package, layout, 4, "solver_contract")
            self.assertEqual(report["status"], "l5_solver_contract_verified")
            self.assertGreater(report["extra_conservative_blocks"], 0)
            with self.assertRaisesRegex(ValueError, "manifest"):
                audit(package, layout, 4)

    def test_solver_contract_still_requires_surfel_source_grow2(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            package, layout = write_package(Path(directory))
            surfel = package / "Level5" / "Surfels" / "Box_0"
            lines = surfel.read_text().splitlines()
            lines[-1] = lines[-1].replace("512 512 512", "526 512 512", 1)
            surfel.write_text("\n".join(lines) + "\n")
            manifest_path = Path(directory) / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["coverage_mode"] = "solver_contract"
            manifest_path.write_text(json.dumps(manifest))
            centers = surfel_contract_centers([surfel])
            self.assertIn((526, 512, 512), centers)
            self.assertTrue(
                contract_required_blocks(set(), centers, 4)
                - covered_blocks(LEVELS[-1], 4)
            )
            with self.assertRaisesRegex(ValueError, "solver-contract"):
                audit(package, layout, 4, "solver_contract")

    def test_parent_guard_and_overlap_are_checked(self) -> None:
        check_layout(LEVELS, (32, 32, 32), 4)
        missing_parent = [boxes.copy() for boxes in LEVELS]
        missing_parent[5] = [(520, 496, 496, 552, 528, 528)]
        with self.assertRaisesRegex(ValueError, "two parent cells"):
            check_layout(missing_parent, (32, 32, 32), 4)
        overlap = [boxes.copy() for boxes in LEVELS]
        overlap[5].append(LEVELS[5][0])
        with self.assertRaisesRegex(ValueError, "overlap"):
            check_layout(overlap, (32, 32, 32), 4)

    def test_two_cell_buffer_covers_targets_and_even_aa_slots(self) -> None:
        l5 = covered_blocks(LEVELS[5], 4)
        self.assertFalse(required_blocks({(512, 512, 512)}, set(), 4) - l5)
        self.assertTrue(required_blocks({(527, 512, 512)}, set(), 4) - l5)


if __name__ == "__main__":
    unittest.main()
