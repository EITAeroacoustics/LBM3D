"""Candidate checks use real Ninja dependencies and independently located trees."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parents[2] / "Tools"


@unittest.skipUnless(
    all(shutil.which(tool) for tool in ("cmake", "ninja", "c++")), "CMake and Ninja"
)
class RuntimeCandidateTest(unittest.TestCase):
    def test_content_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source = root / "source"
            tools = source / "Tools"
            tools.mkdir(parents=True)
            for file in ("runtime_candidate.py", "incremental_build.py"):
                shutil.copyfile(TOOLS / file, tools / file)
            header = root / "dependency.h"
            header.write_text("#define VALUE 1\n")
            (source / "main.cpp").write_text(
                '#include "../dependency.h"\nint main(){return VALUE;}\n'
            )
            (source / "CMakeLists.txt").write_text("""
cmake_minimum_required(VERSION 3.20)
project(Identity LANGUAGES CXX)
if(LBM_PREPROCESS_ONLY)
  add_executable(fwh_archive_contract main.cpp)
  foreach(target exaflow_preprocess exaflow_fwh_pack lbm3d_layout)
    add_executable(${target} main.cpp)
  endforeach()
else()
  add_executable(exaflow main.cpp)
  if(LBM_ENABLE_TEST_HOOKS)
    add_executable(lbm3d_compare_state main.cpp)
    set_target_properties(lbm3d_compare_state PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/Tools/verification")
  endif()
endif()
""")
            copy = root / "other"
            shutil.copytree(source, copy)
            builds = [root / role for role in ("cpu", "gpu", "hooks")]

            def run(*args, reject=None, folder=source):
                result = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        folder / "Tools/runtime_candidate.py",
                        *args,
                    ],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                if reject:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(reject, result.stderr)
                else:
                    self.assertEqual(
                        result.returncode, 0, result.stdout + result.stderr
                    )

            from Tools.runtime_candidate import cache_values, role_for

            for i, path in enumerate(builds):
                pilot = (
                    "LBM_NATIVE_CASE_FIELDS" if i == 0 else "LBM_NATIVE_AA_CHECKPOINT"
                )
                run(
                    "build",
                    "-j",
                    "2",
                    *(["--with-r2"] if i == 0 else []),
                    path,
                    "-DLBM_PREPROCESS_ONLY=" + ("ON" if i == 0 else "OFF"),
                    "-DLBM_BUILD_BENCHMARK_CASES=ON",
                    "-DLBM_DISTRIBUTION_FP32=ON",
                    "-DLBM_ENABLE_TEST_HOOKS=" + ("ON" if i == 2 else "OFF"),
                    f"-D{pilot}=OFF",
                    f"-DAMReX_DIR={tools}",
                    f"-DHDF5_DIR={tools}",
                    folder=copy if i == 1 else source,
                )
                with self.assertRaisesRegex(ValueError, f"Expected {pilot}=OFF"):
                    role_for(cache_values(path) | {pilot: "ON"})
            run("check", *builds)
            from Tools.runtime_candidate import source_id, verify

            identity = source_id(source)
            verify(builds[0], "cpu", identity, require_r2=True)
            fixture = builds[0] / "fwh_archive_contract"
            original = fixture.read_bytes()
            fixture.write_bytes(original + b"x")
            with self.assertRaisesRegex(ValueError, "Program changed"):
                verify(builds[0], "cpu", identity, require_r2=True)
            fixture.write_bytes(original)
            nested = builds[1] / "fwh-cpu"
            nested.mkdir()
            (nested / "CMakeCache.txt").touch()
            (nested / "cmake_install.cmake").touch()
            run("check", *builds)
            run("check", builds[0], builds[2], builds[1], reject="Wrong candidate")
            run("build", "-j", "2", builds[0], reject="File exists")
            output = root / "not-installed"
            for path, message in (
                (copy / "main.cpp", "Source changed"),
                (header, "Dependency changed"),
                (builds[0] / "CMakeCache.txt", "Configuration"),
                (builds[1] / "exaflow", "Program changed"),
                (
                    builds[2] / "Tools/verification/lbm3d_compare_state",
                    "Program changed",
                ),
            ):
                with self.subTest(path=path):
                    original, stamp = path.read_bytes(), path.stat()
                    path.write_bytes(original + b" ")
                    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
                    run("install", *builds, output, reject=message)
                    self.assertFalse(output.exists())
                    path.write_bytes(original)
            run("check", *builds)
