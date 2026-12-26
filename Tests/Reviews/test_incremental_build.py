"""Exercise dependency loss and recovery on the CUDA build host."""

import fcntl
from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

TOOL = Path(__file__).resolve().parents[2] / "Tools" / "incremental_build.py"


class BuildLockTest(unittest.TestCase):
    def test_released_on_failure(self):
        from Tools.incremental_build import BuildBusyError, locked_build

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                with locked_build(root) as build:
                    with self.assertRaises(BuildBusyError), locked_build(root):
                        self.fail("nested lock was granted")
                    build(["missing"])
            with locked_build(root):
                self.assertFalse(list(root.iterdir()))

    @unittest.skipUnless(find_spec("h5py") and find_spec("numpy"), "FW-H readers")
    def test_fwh_busy_directories(self):
        with patch.object(sys, "path", [str(TOOL.parents[1] / "Tests/FWH"), *sys.path]):
            import check_p3
            import check_p3_history
            import check_p3_r2
            import check_p3_r3

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            cache = root / "CMakeCache.txt"
            cache.write_text(f"CMAKE_HOME_DIRECTORY:INTERNAL={check_p3.ROOT}\n")
            args = SimpleNamespace(
                build=root,
                hdf5=root,
                cpu_amrex=root,
                reuse_cpu=False,
                preprocess=root / "exaflow_preprocess",
            )
            child = root / "fwh-cpu"

            def snapshot():
                return {
                    p: (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
                    for p in [root, *root.rglob("*")]
                }

            def busy(directory, call, *params):
                before = snapshot()
                fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    with patch("subprocess.run") as run:
                        with self.assertRaisesRegex(
                            RuntimeError, "Build directory busy"
                        ):
                            call(*params)
                        run.assert_not_called()
                    self.assertEqual(snapshot(), before)
                finally:
                    os.close(fd)

            busy(root, check_p3.geometry_contract, root, root)
            busy(root, check_p3_r2.build_trace, args, "fwh_fault")
            busy(root, check_p3_r3.build_trace, args, "fwh_traffic")
            busy(root, check_p3_history.build_trace, args, "fwh_traffic")
            busy(root, check_p3_r2.cpu, args, root)
            busy(root, check_p3_r2.candidate_cpu, args)
            child.mkdir()
            busy(child, check_p3_r2.cpu, args, root)


@unittest.skipUnless(shutil.which("cmake") and shutil.which("ninja"), "CMake and Ninja")
class IncrementalBuildTest(unittest.TestCase):
    def test_cxx_lost_depfile(self):
        self.check_lost_depfile("CXX", "cpp")

    @unittest.skipUnless(shutil.which("nvcc"), "CUDA")
    def test_lost_depfile(self):
        self.check_lost_depfile("CUDA", "cu")

    def check_lost_depfile(self, language, extension):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build = root / "build"

            def run(*args, success=True):
                result = subprocess.run(
                    args,
                    cwd=root,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    timeout=90,
                )
                self.assertEqual(result.returncode == 0, success, result.stdout)
                return result.stdout

            def invoke(*args, success=True):
                return run(sys.executable, TOOL, build, "-j2", *args, success=success)

            (root / "CMakeLists.txt").write_text(
                f"""cmake_minimum_required(VERSION 3.25)
project(DependencyProbe LANGUAGES {language})
add_library(pair STATIC a.{extension} b.{extension})
add_library(other STATIC other.{extension})
set_property(TARGET pair PROPERTY {language}_COMPILER_LAUNCHER
    "${{CMAKE_CURRENT_SOURCE_DIR}}/launcher")
"""
            )
            launcher = root / "launcher"
            launcher.write_text(
                """#!/bin/sh
set -eu
"$@"
if test -f drop; then
    while test "$1" != -MF; do shift; done
    rm "$2"
fi
"""
            )
            launcher.chmod(0o700)
            header = root / "shared.h"
            header.write_text("#define VALUE 1\n")
            for name in ("a", "b"):
                (root / f"{name}.{extension}").write_text(
                    f'#include "shared.h"\nint {name}() {{ return VALUE; }}\n'
                )
            (root / f"other.{extension}").write_text("int other() { return 0; }\n")
            run("cmake", "-G", "Ninja", "-S", ".", "-B", build)
            fd = os.open(build, os.O_RDONLY | os.O_DIRECTORY)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                self.assertIn("busy", invoke("--preview", success=False))
            finally:
                os.close(fd)

            drop = build / "drop"
            drop.touch()
            self.assertIn("Build rejected", invoke(success=False))
            drop.unlink()
            self.assertIn("real build first", invoke("--preview", success=False))
            other = next(build.rglob(f"other.{extension}.o"))
            stamp = other.stat().st_mtime_ns
            self.assertEqual(invoke().count("Invalidating object"), 2)
            self.assertIn("no work", invoke())
            (root / f"a.{extension}").touch()
            self.assertEqual(invoke().count(f"Building {language} object"), 1)
            header.write_text("#define VALUE 2\n")
            for output in (invoke("--preview"), invoke()):
                self.assertEqual(output.count(f"Building {language} object"), 2, output)
                self.assertIn("libpair.a", output)
            self.assertEqual(other.stat().st_mtime_ns, stamp)
            self.assertIn("no work", invoke())

    def test_preserved_mtime_and_separate_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build = root / "build"
            (root / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.25)\nproject(Clock LANGUAGES CXX)\n"
                "add_executable(a a.cpp)\nadd_executable(b b.cpp)\n"
                'add_custom_command(TARGET a POST_BUILD COMMAND "${CMAKE_COMMAND}" '
                '-P "${CMAKE_SOURCE_DIR}/sync.cmake")\n'
            )
            sync = root / "sync.cmake"
            sync.write_text("")
            header = root / "value with spaces.h"
            header.write_text("#define VALUE 1\n")
            for name in ("a", "b"):
                (root / f"{name}.cpp").write_text(
                    '#include "value with spaces.h"\nint main() {return VALUE+0;}\n'
                )
            subprocess.run(
                ["cmake", "-G", "Ninja", "-S", root, "-B", build],
                check=True,
                capture_output=True,
            )

            def check(name, expected):
                subprocess.run(
                    [sys.executable, TOOL, build, name], check=True, capture_output=True
                )
                self.assertEqual(subprocess.run([build / name]).returncode, expected)

            check("a", 1)
            check("b", 1)
            old = header.stat().st_mtime_ns
            header.write_text("#define VALUE 2\n")
            check("a", 2)
            os.utime(header, ns=(old, old))
            check("b", 2)
            header.write_text("#define VALUE 3\n")
            os.utime(header, ns=(old, old))
            obj = next(build.rglob("a.cpp.o"))
            stamp = obj.stat().st_mtime_ns
            preview = subprocess.run(
                [sys.executable, TOOL, build, "a", "--preview"], capture_output=True
            )
            self.assertNotEqual(preview.returncode, 0)
            self.assertEqual(obj.stat().st_mtime_ns, stamp)
            check("a", 3)
            check("b", 3)
            src = root / "a.cpp"
            old = src.stat().st_mtime_ns
            src.write_text(src.read_text().replace("+0", "+1"))
            os.utime(src, ns=(old, old))
            check("a", 4)
            # Existing build tree first seen by the wrapper.
            from Tools.incremental_build import STATE

            (build / STATE).unlink()
            old = header.stat().st_mtime_ns
            header.write_text("#define VALUE 4\n")
            os.utime(header, ns=(old, old))
            check("a", 5)
            check("b", 4)
            state = (build / STATE).stat().st_mtime_ns
            check("a", 5)
            self.assertEqual((build / STATE).stat().st_mtime_ns, state)

            # A late synchronization must not certify an already compiled object.
            sync.write_text(f'file(WRITE "{header}" "#define VALUE 5\\n")\n')
            src.touch()
            result = subprocess.run(
                [sys.executable, TOOL, build, "a"], capture_output=True
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"Build rejected", result.stderr)
            sync.write_text("")
            os.utime(header, ns=(old, old))
            check("a", 6)
