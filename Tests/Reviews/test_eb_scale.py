"""Check the D96 fixture and run guards without launching MPI or a solver."""

from contextlib import redirect_stderr
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Preprocess"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Core"))
import T72_eb_scale as scale  # noqa: E402
import T76_d96_mapping as mapping_test  # noqa: E402
from sphere_test_common import IBM_LOAD, parse_loads, same_loads  # noqa: E402
from sphere_layout_reference import read_layout  # noqa: E402


def package_header(levels):
    lines = [
        "LBM3D_CASE_V25",
        "dimensionless",
        "2 3 4 4 4 4",
        "0 0 0",
        "0 1 1",
        "1 0.1 0 0",
        "AMReX_EB2 D3Q19_SUBSTEP_V1 4 1e-12 0",
        "6",
        "((0,0,0) (11,95,95) (0,0,0)) 0 0 0.15",
        "((180,0,0) (191,95,95) (0,0,0)) 0 1 0.15",
        "((0,0,0) (191,11,95) (0,0,0)) 1 0 0.15",
        "((0,84,0) (191,95,95) (0,0,0)) 1 1 0.15",
        "((0,0,0) (191,95,11) (0,0,0)) 2 0 0.15",
        "((0,0,84) (191,95,95) (0,0,0)) 2 1 0.15",
        "0 384 0 192 0 192",
        "2 32 2 32 2 32",
    ]
    for level, boxes in enumerate(levels):
        if level:
            lo = ",".join(str(min(b[d] for b in boxes) // 2) for d in range(3))
            hi = ",".join(str(max(b[d] for b in boxes) // 2 - 1) for d in range(3, 6))
            lines.extend(["2", f"(({lo}) ({hi}) (0,0,0))"])
        lines.append(f"({len(boxes)} 0")
        for i, j, k, x, y, z in boxes:
            lines.append(f"(({i},{j},{k}) ({x - 1},{y - 1},{z - 1}) (0,0,0))")
        lines.append(")")
        if level == 0:
            lines.extend(["0", "4"])
    lines.extend(["4", "1"])
    return "\n".join(lines) + "\n"


class D96Scale(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve() / "case"
        scale.generate(self.root)
        self.levels = read_layout(self.root / "refinement_layout.txt", 5)
        self.header = package_header(self.levels)
        for writer in (1, 2, 4):
            package = self.root / f"np{writer}/package"
            package.mkdir(parents=True)
            (package / "Complete").write_text("LBM3D_CASE_V25\n")
            (package / "Header").write_text(self.header)

    def test_cross_partition_reads(self):
        with patch.object(scale, "launch") as launch:
            for writer, reader in ((1, 4), (2, 1), (4, 2)):
                scale.audit(self.root, self.root, writer)
                self.assertEqual(launch.call_args.args[2], reader)
                self.assertEqual(
                    launch.call_args.args[-1],
                    f"package.path={self.root}/np{writer}/package",
                )

    def test_reject_foreign_inputs_before_launch(self):
        inputs = self.root / "inputs"
        inputs.write_text(inputs.read_text().replace("192 96 96", "96 48 48"))
        with (
            patch.object(scale, "launch") as launch,
            patch.object(scale.subprocess, "Popen") as process,
        ):
            for action, args in (
                (scale.audit, (self.root, 1)),
                (scale.solve, (self.root,)),
                (scale.summarize, ()),
            ):
                with (
                    self.subTest(action=action),
                    self.assertRaisesRegex(ValueError, "D96"),
                ):
                    action(self.root, *args)
            launch.assert_not_called()
            process.assert_not_called()

    def test_reject_wrong_package(self):
        package = self.root / "np4/package"
        for original, changed in (
            ("0 384 0 192 0 192", "0 192 0 96 0 96"),
            ("(11,95,95)", "(10,95,95)"),
            ("(31,31,31)", "(30,31,31)"),
            ("(64 0\n", "(63 0\n"),
        ):
            (package / "Header").write_text(self.header.replace(original, changed, 1))
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                scale.package_layout(self.root, package)

    @patch.dict(
        mapping_test.os.environ, CUDA_VISIBLE_DEVICES="3,1,0,2", LBM_GPU_MAP="3,1,0,2"
    )
    def test_mapping_guard_needs_only_package_and_skips_generic_profile(self):
        package = self.root / "np4/package"
        for name in ("inputs", "sphere.stl", "refinement_layout.txt"):
            (self.root / name).unlink()
        (package / "Manifest").write_text(
            "LBM3D_CASE_V25 levels=5 eb2=1 sponge=1 coarse_fine=chen2006_v1\n"
        )
        common = ["T76", __file__, str(package)]
        with patch.object(
            mapping_test.subprocess, "run", side_effect=RuntimeError("mock launch")
        ) as launch:
            with patch.object(sys, "argv", [*common, str(self.root / "timing")]):
                with self.assertRaisesRegex(RuntimeError, "mock launch"):
                    mapping_test.main()
            self.assertEqual(launch.call_args.kwargs["env"]["LBM_GPU_MAP"], "3,1,0,2")
            self.assertIn("lbm3d.mapping=automatic", launch.call_args.args[0])
            with (
                patch.object(
                    sys,
                    "argv",
                    [*common, str(self.root / "default"), "--default-mapping-only"],
                ),
                self.assertRaisesRegex(RuntimeError, "mock launch"),
            ):
                mapping_test.main()
            self.assertFalse(
                any(arg.startswith("lbm3d.mapping") for arg in launch.call_args.args[0])
            )
            launch.reset_mock()
            (package / "Header").write_text("LBM3D_CASE_V25\ndimensionless\n")
            errors = io.StringIO()
            with (
                patch.object(sys, "argv", [*common, str(self.root / "wrong")]),
                redirect_stderr(errors),
                self.assertRaises(SystemExit),
            ):
                mapping_test.main()
            launch.assert_not_called()
            self.assertIn("T76 D96", errors.getvalue())
            self.assertFalse((self.root / "wrong").exists())
            with (
                patch.object(
                    sys,
                    "argv",
                    [*common, str(self.root / "generic"), "--profile-only", "1"],
                ),
                self.assertRaisesRegex(RuntimeError, "mock launch"),
            ):
                mapping_test.main()

    def mapping(self):
        mapping = []
        for boxes in self.levels:
            owners = {}
            for rank in (0, 1):
                ids = list(range(rank, len(boxes), 2))
                cells = sum(scale.overlap(boxes[i], boxes[i]) for i in ids)
                owners[str(rank)] = dict(boxes=ids, cells=cells)
            mapping.append(owners)
        return mapping

    def test_six_faces_count_edges_and_corners_once(self):
        mapping = self.mapping()
        with patch.object(scale, "blocks") as facets:
            facets.return_value = [
                FacetBlock(index) for index in range(len(self.levels[-1]))
            ]
            work = scale.rank_work(self.root, mapping)
            self.assertEqual(sum(row["sponge_cells"] for row in work), 898560)
            self.assertEqual(sum(row["facets"] for row in work), 64)
            mapping[4]["1"]["boxes"].pop()
            with self.assertRaisesRegex(ValueError, "partitioning"):
                scale.rank_work(self.root, mapping)

    def test_force_and_torque_are_separate_vectors(self):
        line = "LBM_IBM_LOAD step=1 force=1,2,3 torque=4,5,6"
        loads = parse_loads(line, IBM_LOAD, 1)
        sampled = line.replace("step=1", "step=2")
        self.assertTrue(
            same_loads(parse_loads(sampled, IBM_LOAD, 2, interval=2), loads)
        )
        with self.assertRaises(ValueError):
            parse_loads(sampled[:-2], IBM_LOAD, 2, interval=2)
        self.assertFalse(same_loads([loads[0][:-1]], loads))
        with self.assertRaises(ValueError):
            parse_loads("LBM_IBM_LOAD step=1 force=1,2 torque=3,4,5,6", IBM_LOAD, 1)

    def test_mixed_blocking_nonblocking_transfers(self):
        log = self.root / "solve.log"
        lines = [
            "EB_PROFILE rank=0 rss_kib=42 isend=100 irecv=4 rchar=1 wchar=1 send=0 recv=0",
            "EB_PROFILE rank=1 rss_kib=44 isend=0 irecv=0 rchar=1 wchar=1 send=4 recv=100",
            "wall=1.0",
        ]
        log.write_text("\n".join(lines))
        scale.profile(log, 2, solver=True)
        log.write_text("\n".join(lines).replace("recv=100", "recv=100 mpi_invalid=1"))
        with self.assertRaisesRegex(ValueError, "Invalid MPI"):
            scale.profile(log, 2, solver=True)
        log.write_text("\n".join(lines).replace("recv=100", "recv=99"))
        with self.assertRaisesRegex(ValueError, "Unbalanced"):
            scale.profile(log, 2, solver=True)
        log.write_text("\n".join(lines).replace(" send=0 recv=0", ""))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            scale.profile(log, 2, solver=True)

    def test_two_step_report(self):
        lines = [
            "LBM_RUN_REFINED package=np4/package version=LBM3D_CASE_V25 "
            "units=dimensionless ranks=2 levels=5 "
            "level_cells=1769472,233472,575488,1277952,2097152 ratio=2 nu=0.0048 "
            "sponge_mode=precomputed sparse_cells=898560 sponge_overlap=rss_local_max_cap",
            "LBM_IBM_LOAD step=1 force=1,0,0 torque=0,0,0",
            "LBM_IBM_LOAD step=2 force=2,0,0 torque=0,0,0",
            "CASE PACKAGE completed step=2 time=4 fine_step=32 level_steps=2,4,8,16,32",
            "EB_PROFILE rank=0 rss_kib=42 isend=1 irecv=2 rchar=1 wchar=1",
            "EB_PROFILE rank=1 rss_kib=44 isend=2 irecv=1 rchar=1 wchar=1",
            "wall=1.0",
        ]
        for level, owners in enumerate(self.mapping()):
            for rank, row in owners.items():
                ids = row["boxes"]
                lines.append(
                    f"CASE_MAPPING level={level} rank={rank} boxes={len(ids)} "
                    f"cells={row['cells']} box_ids={','.join(map(str, ids))}"
                )
        log = self.root / "solve.log"
        text = "\n".join(lines) + "\n"
        (self.root / "progress.json").write_text("{}")
        with patch.object(
            scale, "blocks", return_value=[FacetBlock(i) for i in range(64)]
        ):
            log.write_text(text)
            self.assertEqual(len(scale.solver_report(self.root)["force_torque"]), 2)
            for original, wrong in (("time=4", "time=2"), ("898560", "898561")):
                log.write_text(text.replace(original, wrong))
                with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                    scale.solver_report(self.root)


class FacetBlock:
    def __init__(self, index):
        self.index = index

    def read_bytes(self, *, checksum):
        return f"LBM3D_EB2_FACETS_V1 {self.index} 1\n".encode()


if __name__ == "__main__":
    unittest.main()
