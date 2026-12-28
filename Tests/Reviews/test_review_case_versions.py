"""Exercise the manual case marker check against isolated Git snapshots."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CHECK = Path(__file__).resolve().parents[2] / "Tools" / "review_case_versions.py"
HEADER = Path("Source/CaseIO/CasePackagePrivate.H")


def write_header(root: Path, *numbers: int) -> None:
    (root / HEADER).write_text(
        "".join(
            f'inline constexpr char const* case_version_v{n} = "LBM3D_CASE_V{n}";\n'
            for n in numbers
        ),
        encoding="utf-8",
    )


class CaseVersionsTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "逐面 candidate"
        self.peer = self.root.parent / "EB2"
        self.env = {
            key: val for key, val in os.environ.items() if not key.startswith("GIT_")
        }
        self.env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
        (self.root / HEADER).parent.mkdir(parents=True)
        self.git("init", "-q")
        write_header(self.root, 13, 17)
        self.git("add", ".")
        self.git("commit", "-qm", "common")
        self.git("clone", "-q", ".", str(self.peer))

    def git(self, *args: str) -> str:
        return subprocess.check_output(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.org", *args],
            cwd=self.root,
            env=self.env,
            text=True,
        )

    def check(self, code: int, *args: str) -> str:
        result = subprocess.run(
            [sys.executable, str(CHECK), *args],
            cwd=self.root,
            env=self.env,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, code, result.stderr or result.stdout)
        return result.stdout

    def test_staged_collision_and_working_tree_fix_are_distinct(self):
        write_header(self.peer, 17, 18)
        write_header(self.root, 13, 17, 18)
        self.git("add", ".")
        write_header(self.root, 13, 17, 19)
        before = self.git("diff", "--cached")
        peer = ("--peer", str(self.peer))
        self.assertIn("Removed V13", self.check(0, *peer))
        self.assertIn("New on both sides   V18", self.check(1, "--staged", *peer))
        self.assertEqual(self.git("diff", "--cached"), before)
        self.assertIn("V19", (self.root / HEADER).read_text())

    def test_diverged_commits_use_merge_base(self):
        write_header(self.root, 17, 18)
        self.git("commit", "-qam", "geometry")
        self.git("branch", "geometry")
        self.git("checkout", "-qb", "faces", "HEAD^")
        write_header(self.root, 13, 17, 18)
        self.git("commit", "-qam", "face states")
        self.check(1, "--against", "geometry")

    def test_vismf_and_mpio_versions_are_independent(self):
        for root in (self.root, self.peer):
            with (root / HEADER).open("a") as stream:
                stream.write('auto case_version_vismf = "LBM3D_CASE_VISMF_2";\n')
        self.assertIn(
            "New on both sides   VISMF_2", self.check(1, "--peer", str(self.peer))
        )
        write_header(self.root, 13, 17, 2)
        self.check(0, "--peer", str(self.peer))

    def test_inherited_numbers_are_not_new(self):
        self.check(0, "--against", "HEAD")
        self.check(0, "--peer", str(self.peer))

    def test_unknown_ref_or_missing_header_is_incomplete(self):
        self.check(2, "--against", "missing-branch")
        (self.peer / HEADER).unlink()
        self.check(2, "--peer", str(self.peer))

    def test_invalid_declarations_are_not_a_clean_result(self):
        write_header(self.root, 13, 17, 17)
        self.check(2, "--against", "HEAD")
        (self.root / HEADER).write_text('case_version_v18 = "LBM3D_CASE_V19";')
        self.check(2, "--against", "HEAD")

    def test_partly_unrecognized_header_is_incomplete(self):
        with (self.root / HEADER).open("a") as stream:
            stream.write("inline auto case_version_v18 = CUSTOM_MARKER;\n")
        self.check(2, "--against", "HEAD")

    def test_commented_out_number_is_not_allocated(self):
        write_header(self.peer, 17, 18)
        with (self.root / HEADER).open("a") as stream:
            stream.write('// case_version_v18 = "LBM3D_CASE_V18";\n')
        self.check(0, "--peer", str(self.peer))


if __name__ == "__main__":
    unittest.main()
