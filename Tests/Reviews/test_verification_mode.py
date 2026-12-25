"""Acceptance checks must never report success after Python strips assertions."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class VerificationModeTest(unittest.TestCase):
    def reject(self, work, level, script, args, message, marker):
        result = subprocess.run(
            [sys.executable, "-B", ROOT / "Tests/Core" / script, *args],
            cwd=work,
            env=dict(
                os.environ,
                # Both executables and mpirun are stubs. A host-only CI mask
                # must not short-circuit the assertion check in the launcher.
                CUDA_VISIBLE_DEVICES="stub0,stub1,stub2,stub3",
                LBM_GPU_MAP="stub0,stub1,stub2,stub3",
                PYTHONOPTIMIZE=str(level),
                PATH=str(work) + os.pathsep + os.environ["PATH"],
            ),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(message, result.stderr)
        self.assertNotIn(marker, result.stdout + result.stderr)

    def test_empty_program_and_empty_mesh(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            noop = Path(shutil.which("true")).resolve()
            (work / "mpirun").symlink_to(noop)
            mesh = work / "empty.xdmf"
            mesh.write_text("<Xdmf><Domain><Grid/></Domain></Xdmf>")
            for level in (0, 1, 2):
                with self.subTest(level=level, case="control"):
                    self.reject(
                        work,
                        level,
                        "T82_probe_checkpoint.py",
                        [noop, noop, "--only", "control"],
                        "enabled Python assertions" if level else "AssertionError",
                        "T82_SELECTED_PASS",
                    )
                with self.subTest(level=level, case="mesh"):
                    self.reject(
                        work,
                        level,
                        "check_mesh_field.py",
                        [mesh],
                        "Expected two mesh frames",
                        "MESH_FIELD_PASS",
                    )
