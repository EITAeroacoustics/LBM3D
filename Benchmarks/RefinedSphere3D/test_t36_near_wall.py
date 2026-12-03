"""Check that near-wall samples belong to the completed T35 run."""

import copy
import tempfile
import unittest
from pathlib import Path

from Benchmarks.RefinedSphere3D.T36_near_wall import (
    case_inputs_and_layout,
    sha256_file,
    verify_t35_evidence,
)


class T35EvidenceTest(unittest.TestCase):
    def test_rejects_mismatched_run_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            sample_output = Path(directory) / "sample_points_output.csv"
            sample_output.write_text("point,level,i,j,k,rho,ux,uy,uz\n")
            metadata = {
                "package_header_sha256": "a" * 64,
                "sample_points_input_sha256": "b" * 64,
                "input_sha256": "c" * 64,
                "layout_sha256": "d" * 64,
            }
            result = {
                "status": "trial_complete",
                "evidence": {
                    **metadata,
                    "sample_points_output_sha256": sha256_file(sample_output),
                },
            }
            verify_t35_evidence(metadata, result, sample_output)

            old_metadata = copy.deepcopy(metadata)
            del old_metadata["input_sha256"]
            with self.assertRaisesRegex(ValueError, "rerun prepare"):
                verify_t35_evidence(old_metadata, result, sample_output)

            for name in (
                "package_header_sha256",
                "input_sha256",
                "layout_sha256",
                "sample_points_input_sha256",
                "sample_points_output_sha256",
            ):
                with self.subTest(name=name):
                    mismatch = copy.deepcopy(result)
                    mismatch["evidence"][name] = "0" * 64
                    with self.assertRaisesRegex(ValueError, name):
                        verify_t35_evidence(metadata, mismatch, sample_output)

            failed = copy.deepcopy(result)
            failed["status"] = "failed"
            with self.assertRaisesRegex(ValueError, "completed trial"):
                verify_t35_evidence(metadata, failed, sample_output)

            sample_output.write_text(
                "point,level,i,j,k,rho,ux,uy,uz\n0,0,0,0,0,1,0,0,0\n"
            )
            with self.assertRaisesRegex(ValueError, "sample_points_output_sha256"):
                verify_t35_evidence(metadata, result, sample_output)

    def test_case_inputs_match_package_and_layout(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "package"
            package.mkdir()
            other_package = root / "other_package"
            other_package.mkdir()
            layout = root / "refinement_layout.txt"
            layout.write_text("layout\n")
            inputs = root / "inputs"
            inputs.write_text(
                "package.path = package\n"
                "refinement.layout_file = refinement_layout.txt\n"
            )
            self.assertEqual(
                case_inputs_and_layout(package), (inputs.resolve(), layout.resolve())
            )

            inputs.write_text(
                "package.path = other_package\n"
                "refinement.layout_file = refinement_layout.txt\n"
            )
            with self.assertRaisesRegex(ValueError, "different package"):
                case_inputs_and_layout(package)


if __name__ == "__main__":
    unittest.main()
