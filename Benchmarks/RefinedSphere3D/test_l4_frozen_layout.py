"""Check reproducible L4 layout generation and snapshot-free package audit."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sphere_layout_reference import (  # noqa: E402
    check_layout,
    covered_blocks,
    read_layout,
    write_layout,
)
import T56_rectangular_sphere_grid as rectangular  # noqa: E402
import T39_l4_package_support as audit  # noqa: E402
from T38_l4_surface_shell import exact_box_paths, exact_surfel_paths  # noqa: E402


class FrozenL4LayoutTest(unittest.TestCase):
    def test_split_parent_guard_and_partial_blocks(self) -> None:
        # A guard can span touching boxes. Removing an interior slab must
        # fail even though the parent's bounding box is unchanged.
        parents = [(0, 0, 0, 4, 8, 8), (4, 0, 0, 5, 8, 8), (5, 0, 0, 8, 8, 8)]
        child = [(4, 4, 4, 12, 12, 12)]
        check_layout([parents, child])
        with self.assertRaisesRegex(ValueError, "audit block edge"):
            check_layout([parents, [(4, 4, 4, 10, 12, 12)]], 4)
        with self.assertRaisesRegex(ValueError, "two parent cells"):
            check_layout([parents[::2], child])
        with self.assertRaisesRegex(ValueError, "parent aligned"):
            check_layout([parents, [(5, 4, 4, 12, 12, 12)]])
        self.assertEqual(
            covered_blocks([(-1, 0, 0, 5, 4, 3)], 4), {(-1, 0, 0), (0, 0, 0), (1, 0, 0)}
        )

    def test_d96_rectangular_layout_replay(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "layout"
            levels = rectangular.copy_layout(path, 4)
            self.assertEqual(tuple(map(len, levels)), (54, 12, 12, 8))
            self.assertEqual(
                hashlib.sha256(path.read_bytes()).hexdigest(),
                rectangular.LAYOUT_HASHES[4],
            )
            with self.assertRaisesRegex(ValueError, "Changed T56"):
                with patch.dict(rectangular.LAYOUT_HASHES, {4: "bad"}):
                    rectangular.copy_layout(path, 4)

    def test_invalid_layout_records_are_rejected_before_overwrite(self) -> None:
        box = (0, 0, 0, 8, 8, 8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "layout.txt"
            for levels in (
                [[box]],
                [[box]] * 18,
                [[box], []],
                [[box], [(-1, 0, 0, 2, 2, 2)]],
                [[box], [(0, 0, 0, 2, 2, 2**31)]],
                [[box], [(0, 0, 0, 2, 0, 2)]],
            ):
                with self.subTest(levels=levels):
                    records = [
                        f"{level} {' '.join(map(str, record))}"
                        for level, boxes in enumerate(levels)
                        for record in boxes
                    ]
                    text = (
                        f"LBM3D_REFINEMENT_LAYOUT_V1\n{len(levels)} {len(records)}\n"
                        + "\n".join(records)
                        + "\n"
                    )
                    path.write_text(text)
                    with self.assertRaises(ValueError):
                        read_layout(path, len(levels))
                    path.write_text("original")
                    with self.assertRaises(ValueError):
                        write_layout(path, levels)
                    self.assertEqual(path.read_text(), "original")

    def test_missing_zero_record_box_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory)
            transport = package / "ReflectedTransport" / "Level_4"
            surfels = package / "Level4" / "Surfels"
            transport.mkdir(parents=True)
            surfels.mkdir(parents=True)
            for box_id in range(3):
                (transport / f"Box_{box_id}").write_text("0 0\n")
                (surfels / f"Box_{box_id}").write_text("0 0\n")
            self.assertEqual(len(exact_box_paths(transport, 3, "L4 transport")), 3)
            self.assertEqual(len(exact_surfel_paths(package, 4, 3)), 3)
            (transport / "Box_1").unlink()
            with self.assertRaisesRegex(ValueError, "Incomplete L4 transport records"):
                exact_box_paths(transport, 3, "L4 transport")
            (surfels / "Box_1").unlink()
            with self.assertRaisesRegex(ValueError, "Incomplete L4 Surfel records"):
                exact_surfel_paths(package, 4, 3)

    def test_generator_copies_checked_in_layout(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "case"
            subprocess.run(
                [
                    sys.executable,
                    str(HERE / "T38_l4_surface_shell.py"),
                    str(output),
                    "--frozen-layout",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            frozen = audit.FROZEN_LAYOUT.read_bytes()
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual((output / "refinement_layout.txt").read_bytes(), frozen)
            self.assertEqual(
                manifest["layout_sha256"], hashlib.sha256(frozen).hexdigest()
            )
            settings, digest = audit.check_source_inputs(output.resolve() / "package")
            self.assertEqual(manifest["input_sha256"], digest)
            self.assertEqual(manifest["x_sponge_cells"], [12, 12])
            for face in ("x_min", "x_max"):
                self.assertEqual(settings[f"sponge.{face}.thickness_cells"], "12")
            self.assertEqual(manifest["l4_block_edge"], 4)
            self.assertEqual(manifest["support_buffer_cells"], 2)
            self.assertEqual(
                manifest["level_cells"], [1769472, 105920, 224832, 132992, 389632]
            )
            self.assertEqual(manifest["level_boxes"], [54, 120, 216, 672, 637])
            self.assertEqual(manifest["added_parent_cells"]["L3"], 768)
            self.assertEqual(
                manifest["weighted_cell_updates_per_coarse_step"], 10178688
            )
            self.assertEqual(manifest["support_source"], "checked_in_frozen_layout")
            self.assertEqual(manifest["l4_sampled_ray_thickness"]["ray_count"], 2054)
            self.assertEqual(
                manifest["l4_sampled_ray_thickness"]["sampled_min_inner_cells"], 3.0
            )
            self.assertEqual(
                manifest["l4_sampled_ray_thickness"]["sampled_min_outer_cells"], 3.75
            )
            import h5py
            import xml.etree.ElementTree as ET

            entry = output / "surface_shell_center_y.xdmf"
            grid = ET.parse(entry).find("Domain/Grid")
            count = int(grid.find("Topology").attrib["NumberOfElements"])
            self.assertGreater(count, 0)
            with h5py.File(entry.with_suffix(".h5")) as archive:
                self.assertEqual(archive["connectivity"].shape, (count, 4))
                self.assertEqual(archive["refinement_level"].shape, (count,))
                self.assertEqual(archive["cell_width"].shape, (count,))
                for item in grid.iter("DataItem"):
                    filename, dataset = item.text.split(":")
                    self.assertEqual(filename, entry.with_suffix(".h5").name)
                    self.assertIn(dataset, archive)

    def test_audit_without_snapshot_requires_frozen_sha(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "package"
            package.mkdir()
            layout = root / "refinement_layout.txt"
            layout.write_bytes(audit.FROZEN_LAYOUT.read_bytes())
            digest = hashlib.sha256(layout.read_bytes()).hexdigest()
            input_hash = "a" * 64
            manifest = {
                "layout_sha256": digest,
                "input_sha256": input_hash,
                "level_boxes": [1] * 5,
                "l4_block_edge": 4,
                "support_source": "checked_in_frozen_layout",
                "frozen_layout_sha256": digest,
            }
            (root / "manifest.json").write_text(json.dumps(manifest))
            support = (
                {(768, 768, 768)},
                {(768, 768, 768)},
                {(768, 768, 768)},
                {"sources": 1, "targets": 1, "gradients": 1, "surfels": 1},
            )
            thickness = {
                "missing_surface_rays": 0,
                "sampled_min_inner_cells": 3.0,
                "sampled_min_outer_cells": 3.75,
            }
            output = root / "audit.json"
            argv = [
                "T39_l4_package_support.py",
                str(package),
                str(layout),
                str(output),
                "--block-edge",
                "4",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(audit, "check_support_case", return_value={}),
                patch.object(
                    audit,
                    "check_source_inputs",
                    return_value=({"refinement.layout_file": str(layout)}, input_hash),
                ),
                patch.object(
                    audit, "read_layout", return_value=[[(0, 0, 0, 1, 1, 1)]] * 5
                ),
                patch.object(audit, "support_cells", return_value=support),
                patch.object(
                    audit,
                    "buffered_blocks",
                    return_value=({(768, 768, 768)}, {(192, 192, 192)}),
                ),
                patch.object(audit, "validate") as validate,
                patch.object(
                    audit,
                    "effective_lower_level_cuts",
                    return_value={f"L{level}": 0 for level in range(4)},
                ),
                patch.object(audit, "occupied", return_value={(768, 768, 768)}),
                patch.object(audit, "sampled_ray_thickness", return_value=thickness),
                patch.object(audit, "radial_extents", return_value={}),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                audit.main()
                report = json.loads(output.read_text())
                self.assertIsNone(report["source_snapshot"])
                self.assertEqual(report["layout_sha256"], digest)
                self.assertEqual(
                    report["effective_lower_level_cut_cells"],
                    {f"L{level}": 0 for level in range(4)},
                )
                validate.assert_called_once()

                snapshot = root / "source_snapshot"
                snapshot.mkdir()
                snapshot_provenance = {"support_layout_sha256": "b" * 64}
                manifest["support_source"] = str(snapshot.resolve())
                manifest.update(snapshot_provenance)
                (root / "manifest.json").write_text(json.dumps(manifest))
                with (
                    patch.object(
                        sys,
                        "argv",
                        [*argv, "--source-snapshot", str(snapshot)],
                    ),
                    patch.object(
                        audit,
                        "check_support_case",
                        side_effect=[
                            {"support_layout_sha256": digest},
                            snapshot_provenance,
                        ]
                        * 2,
                    ),
                ):
                    audit.main()
                    self.assertEqual(
                        json.loads(output.read_text())["source_snapshot"],
                        str(snapshot.resolve()),
                    )
                    report = json.loads(output.read_text())
                    self.assertEqual(report["support_layout_sha256"], digest)
                    self.assertEqual(
                        report["source_snapshot_evidence"], snapshot_provenance
                    )
                    manifest["support_layout_sha256"] = "c" * 64
                    (root / "manifest.json").write_text(json.dumps(manifest))
                    with self.assertRaisesRegex(ValueError, "Surfel source"):
                        audit.main()

                manifest["support_source"] = "checked_in_frozen_layout"
                manifest["support_layout_sha256"] = "b" * 64
                layout.write_text("altered layout\n")
                manifest["layout_sha256"] = hashlib.sha256(
                    layout.read_bytes()
                ).hexdigest()
                (root / "manifest.json").write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, "checked-in L4 layout"):
                    audit.main()


if __name__ == "__main__":
    unittest.main()
