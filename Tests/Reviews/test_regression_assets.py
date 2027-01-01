"""Read-only checks for archived evidence and live regression inputs."""

import csv
import json
import unittest

from Tools import plan_regression as regression


class RegressionAssets(unittest.TestCase):
    def test_phase_ledger(self):
        root = regression.ROOT
        ledger = root / regression.PHASE_LEDGER
        self.assertFalse((root / "Docs/phase-acceptance.csv").exists())
        with ledger.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 11)
        self.assertEqual(len({row["编号"] for row in rows}), len(rows))
        waiting = {"I-01", "I-02", "I-03"}
        self.assertEqual({r["编号"] for r in rows if r["状态"] == "待验证"}, waiting)
        for row in rows:
            if row["编号"] not in waiting:
                self.assertEqual(row["状态"], "通过")
                self.assertTrue((root / row["证据路径"]).is_file(), row["编号"])
        # Relocation must preserve the original ledger, including pending items.
        self.assertEqual(
            regression.file_digest(ledger),
            "38a1b8773ece921d3839ef6d634b02def5eb3a8202b20dbb263570cae47b9876",
        )

    def test_dns_inputs(self):
        from Benchmarks.TGV3D.T07_dns_re1600 import INPUT_SHA256

        for grid, digest in INPUT_SHA256.items():
            path = regression.ROOT / f"Benchmarks/TGV3D/inputs_dns_re1600_{grid}"
            self.assertEqual(regression.file_digest(path), digest, path)
        # T09 is a frozen reproduction, distinct from T11's rank comparison.
        bits = regression.ROOT / "Benchmarks/TGV3D/reference_tgv128_bits_20261130.json"
        self.assertEqual(
            regression.file_digest(bits),
            "599a9c0b12632e88b3e3657767eef4852069c29cc170a5d7314b8e4b99d2319b",
        )
        self.assertEqual(
            json.loads(bits.read_text())["input_sha256"], INPUT_SHA256[128]
        )

    def test_fwh_v1_reference(self):
        # The current sample is V2. Only the matching V1 release can replay this digest.
        path = regression.ROOT / "Tests/FWH/v1/expected.json"
        self.assertEqual(
            regression.file_digest(path),
            "542462ed541a8d1a2cef8e4eb98de841faf667595d840cc28a91ee9f5a642437",
        )

    def test_re250_protocol(self):
        # T40 and T49 include this exact protocol digest in their evidence.
        self.assertEqual(
            regression.file_digest(
                regression.ROOT / "Benchmarks/RefinedSphere3D/ACCEPTANCE.md"
            ),
            "682c0cba52ec5ceaa5d010ced4111a2543986e01f82b92c810e39b74a6bb0c61",
        )

    def test_re100_re300_protocol(self):
        # T53 is also called by T54. A protocol change needs separate review.
        self.assertEqual(
            regression.file_digest(
                regression.ROOT / "Benchmarks/RefinedSphere3D/RE100_RE300_ACCEPTANCE.md"
            ),
            "5583a4511d2fdcef036739d0056a3b15c1a09eadffb520d1b60c5c5bb81557b6",
        )

    @unittest.skipUnless(regression.ACOUSTIC_JOBS, "FW-H kit not present")
    def test_fwh_manifest(self):
        root = regression.ROOT
        members = regression.read_checksums(root / regression.FWH_MANIFEST)
        for path, digest in members.items():
            with self.subTest(path=path):
                file = root / path
                self.assertEqual(file.resolve(), file)
                self.assertEqual(regression.file_digest(file), digest)
