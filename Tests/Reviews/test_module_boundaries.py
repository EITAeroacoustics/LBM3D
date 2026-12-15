"""Check module imports, target links and installation in isolated source trees."""

import tempfile
import unittest
from pathlib import Path

from Tools.check_module_boundaries import check_repository, installed_header_sets

CMAKE = """\
set(lbm3d_caseio_headers Source/CaseIO/Package.H)
if (LBM_PREPROCESS_ONLY)
    list(APPEND lbm3d_caseio_headers Source/Preprocess/Writer.H)
    install(FILES ${lbm3d_caseio_headers}
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/lbm3d)
    return()
endif ()
install(FILES Source/LBM3D/Core.H ${lbm3d_caseio_headers}
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/lbm3d)
"""


class ModuleBoundariesTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cmake = self.root / "CMakeLists.txt"
        self.cmake.write_text(CMAKE)
        self.package = self.write("CaseIO/Package.H")
        self.writer = self.write("Preprocess/Writer.H", '#include "Package.H"')
        self.core = self.write("LBM3D/Core.H")
        self.write("Solver/Driver.H", '#include "Core.H"')

    def write(self, name: str, text: str = "") -> Path:
        path = self.root / "Source" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def test_cpu_append_does_not_leak_into_cuda(self):
        self.assertEqual(
            installed_header_sets(self.root),
            ([{self.package, self.writer}, {self.package, self.core}], []),
        )
        self.assertEqual(check_repository(self.root), [])

    def test_core_must_not_depend_on_driver(self):
        self.write("LBM3D/Advance.cpp", '#include "../Solver/Driver.H"')
        self.assertEqual(
            check_repository(self.root),
            [
                "Source/LBM3D/Advance.cpp includes ../Solver/Driver.H "
                "from forbidden module Solver"
            ],
        )

    def test_core_must_not_link_hierarchy_even_without_header_imports(self):
        self.cmake.write_text(
            CMAKE + "target_link_libraries(lbm3d_solver PRIVATE lbm3d_hierarchy)\n"
        )
        self.assertEqual(
            check_repository(self.root),
            ["CMakeLists.txt: lbm3d_solver links forbidden target lbm3d_hierarchy"],
        )

    def test_alias_and_conditional_links_in_backend_file(self):
        self.cmake.write_text(CMAKE + "add_library(Flow ALIAS lbm3d_solver)\n")
        backend = self.root / "cmake" / "PreprocessTargets.cmake"
        backend.parent.mkdir()
        backend.write_text(
            """\
target_link_libraries(lbm3d_preprocess PRIVATE
    lbm3d_caseio_writer # Keep the CPU and CUDA builds separate.
    "$<BUILD_INTERFACE:Flow>")
target_link_libraries(lbm3d_caseio INTERFACE LBM3D::ibm)
"""
        )
        self.assertEqual(
            check_repository(self.root),
            [
                "cmake/PreprocessTargets.cmake: lbm3d_preprocess links forbidden target lbm3d_solver",
                "cmake/PreprocessTargets.cmake: lbm3d_caseio links forbidden target lbm3d_ibm",
            ],
        )

    def test_public_layers_and_external_consumers(self):
        self.cmake.write_text(
            CMAKE
            + """\
add_library(LBM3D::solver ALIAS lbm3d_solver)
target_link_libraries(lbm3d_solver PUBLIC AMReX::amrex_3d) # lbm3d_ibm
target_link_libraries(lbm3d_solver PRIVATE /opt/lbm3d_deps/libsupport.a)
target_link_libraries(lbm3d_hierarchy PUBLIC LBM3D::solver)
target_link_libraries(lbm3d_ibm PUBLIC lbm3d_solver)
target_link_libraries(lbm3d_caseio_writer PUBLIC lbm3d_caseio Threads::Threads)
target_link_libraries(probe PRIVATE lbm3d_solver lbm3d_caseio)
message("target_link_libraries(lbm3d_solver PRIVATE lbm3d_caseio)")
#[=[
target_link_libraries(lbm3d_solver PRIVATE lbm3d_ibm)
]=]
"""
        )
        self.assertEqual(check_repository(self.root), [])

    def test_cuda_public_header_needs_installed_dependency(self):
        self.write("LBM3D/Private.H")
        self.core.write_text('#include "Private.H"')
        self.assertEqual(
            check_repository(self.root),
            [
                "CUDA installed Source/LBM3D/Core.H includes "
                "uninstalled Source/LBM3D/Private.H"
            ],
        )

    def test_cpu_append_checked_with_or_without_document_install(self):
        self.write("Preprocess/Private.H")
        self.writer.write_text('#include "Private.H"')
        docs = "install(FILES Examples/README.md DESTINATION docs)\n"
        for prefix in ("", docs):
            with self.subTest(prefix=prefix):
                self.cmake.write_text(
                    prefix + "set(private Source/Preprocess/Private.H)\n" + CMAKE
                )
                self.assertEqual(
                    check_repository(self.root),
                    [
                        "CPU installed Source/Preprocess/Writer.H includes "
                        "uninstalled Source/Preprocess/Private.H"
                    ],
                )

    def test_missing_backend_manifest_is_not_a_pass(self):
        self.cmake.write_text(CMAKE.split("endif")[0])
        self.assertEqual(
            check_repository(self.root),
            ["Expected one CUDA public-header install in CMakeLists.txt"],
        )


if __name__ == "__main__":
    unittest.main()
