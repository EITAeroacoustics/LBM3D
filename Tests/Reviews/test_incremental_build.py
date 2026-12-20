"""Exercise dependency loss and recovery on the CUDA build host."""

import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[2] / "Tools" / "incremental_build.py"


@unittest.skipUnless(shutil.which("nvcc") and shutil.which("ninja"), "CUDA and Ninja")
class IncrementalBuildTest(unittest.TestCase):
    def test_lost_depfile(self):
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
                """cmake_minimum_required(VERSION 3.25)
project(DependencyProbe LANGUAGES CUDA)
add_library(pair STATIC a.cu b.cu)
add_library(other STATIC other.cu)
set_property(TARGET pair PROPERTY CUDA_COMPILER_LAUNCHER
    "${CMAKE_CURRENT_SOURCE_DIR}/launcher")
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
                (root / f"{name}.cu").write_text(
                    f'#include "shared.h"\nint {name}() {{ return VALUE; }}\n'
                )
            (root / "other.cu").write_text("int other() { return 0; }\n")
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
            other = next(build.rglob("other.cu.o"))
            stamp = other.stat().st_mtime_ns
            self.assertEqual(invoke().count("Invalidating object"), 2)
            self.assertIn("no work", invoke())
            (root / "a.cu").touch()
            self.assertEqual(invoke().count("Building CUDA object"), 1)
            header.write_text("#define VALUE 2\n")
            for output in (invoke("--preview"), invoke()):
                self.assertEqual(output.count("Building CUDA object"), 2, output)
                self.assertIn("libpair.a", output)
            self.assertEqual(other.stat().st_mtime_ns, stamp)
            self.assertIn("no work", invoke())
