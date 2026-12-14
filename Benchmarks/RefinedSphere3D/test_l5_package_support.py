"""Exercise L5 support auditing without a GPU or AMReX package writer."""

from __future__ import annotations

import hashlib
import json
import struct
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
    support_cells,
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


def write_eb_block(
    package: Path, target_x: int = 512, source_x: int = 512, reflections: int = 1
) -> None:
    # Minimal binary V23 block with a +x source, one path and one neighbor.
    data = bytearray()

    def emit(fmt, *values):
        data.extend(struct.pack("=" + fmt, *values))

    emit("Q3i", 0x4542325F56323001, 5, 4, 0)
    for _ in range(3):
        emit("2i2d", 496, 527, 0, 0.03125)
    emit("Q3id192x", 1, 512, 512, 512, 1)
    volume = 0.0000152587890625
    emit("Q3id24x", 1, source_x, 512, 512, volume)
    emit("Qd72x", 1, volume if reflections % 2 else 0)
    emit("5i", target_x, 512, 512, 2 if reflections % 2 else 1, reflections)
    emit("d24xd24xd24x", volume, volume, volume if reflections else 0)
    emit("136xQ3i24xQ3i24x", 1, source_x, 512, 512, 1, 510, 512, 512)
    checksum = 14695981039346656037
    for byte in data:
        checksum = ((checksum ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    emit("Q", checksum)
    (package / "EB2").mkdir(exist_ok=True)
    (package / "EB2" / "Box_0").write_bytes(data)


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
    (package / "Complete").write_text("LBM3D_CASE_V23\n")
    (package / "Header").write_text(
        "\n".join(
            (
                "LBM3D_CASE_V23",
                "dimensionless",
                "2 3 0 0 0 0",
                "0 0 0",
                "0 1 1",
                "1 0.1 0 0",
                "AMReX_EB2 D3Q19_SUBSTEP_V1 4 1e-12 0",
                "2",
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
        record = "LBM3D_EB2_FLUID_V23 0 0 0\n"
        if level == 5:
            record = (
                "LBM3D_EB2_FLUID_V23 0 1 0\n512 512 512 0.0000152587890625 16 16 16\n"
            )
        (directory / "Box_0").write_text(record)
    write_eb_block(package)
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
    def test_v23_sponge_header_is_audited(self) -> None:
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
            self.assertEqual(result["package_version"], "LBM3D_CASE_V23")
            header_path.write_text(header.replace("\n2 3 0 0 0 0\n", "\n1 1 0 0 0 0\n", 1))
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
            (package / "EB2" / "Box_0").unlink()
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
                "LBM3D_EB2_FLUID_V23 0 1 0\n256 256 256 0.0001 16 16 16\n"
            )
            with self.assertRaisesRegex(ValueError, "coarser effective cell"):
                audit(package, layout, 4)

    def test_target_without_two_cell_buffer_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            package, layout = write_package(Path(directory))
            write_eb_block(package, target_x=526)
            with self.assertRaisesRegex(ValueError, "two-cell buffer"):
                audit(package, layout, 4)

    def test_solver_contract_keeps_target_valid_without_extra_target_buffer(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            package, layout = write_package(Path(directory))
            write_eb_block(package, target_x=526)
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
            write_eb_block(package, source_x=526)
            manifest_path = Path(directory) / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["coverage_mode"] = "solver_contract"
            manifest_path.write_text(json.dumps(manifest))
            _, centers, _, _ = support_cells(package, 5, 0.03125)
            self.assertIn((526, 512, 512), centers)
            self.assertTrue(
                contract_required_blocks(set(), centers, 4)
                - covered_blocks(LEVELS[-1], 4)
            )
            with self.assertRaisesRegex(ValueError, "solver-contract"):
                audit(package, layout, 4, "solver_contract")

    def test_eb_checksum_and_truncation(self):
        with tempfile.TemporaryDirectory() as directory:
            package, layout = write_package(Path(directory))
            path = package / "EB2" / "Box_0"
            original = path.read_bytes()
            for broken in [
                original[:-10],
                original + b"x",
                original[:-1] + bytes([original[-1] ^ 1]),
            ]:
                path.write_bytes(broken)
                with self.assertRaises(ValueError):
                    audit(package, layout, 4)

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
