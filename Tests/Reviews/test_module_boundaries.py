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
        self.write("Solver/SingleLevelDriver.H", '#include "Core.H"')

    def write(self, name: str, text: str = "") -> Path:
        path = self.root / "Source" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def test_sliding_headers_only_consume_collision(self):
        self.write("LBM3D/Collision.H")
        transfer = self.write("SlidingInterface/Transfer.H", "#include <Collision.H>")
        self.write("SlidingInterface/Meridian.H", '#include "Transfer.H"')
        self.assertFalse(check_repository(self.root))
        transfer.write_text("#include <Core.H>")
        self.core.write_text("#include <Meridian.H>")
        findings = check_repository(self.root)
        for forbidden in (
            "Core.H from forbidden module LBM3D",
            "Meridian.H from forbidden module SlidingInterface",
        ):
            self.assertTrue(any(forbidden in line for line in findings), findings)

    def test_preprocessor_only_imports_host_surface_support(self):
        self.write("Sampling/SurfaceSupport.H")
        self.write("Sampling/SurfelSampler.H")
        entry = self.write("Preprocess/preprocess.cpp", "#include <SurfaceSupport.H>")
        self.assertFalse(check_repository(self.root))
        entry.write_text("#include <SurfelSampler.H>")
        self.assertTrue(
            any("SurfelSampler.H" in s for s in check_repository(self.root))
        )

    def test_mpi_version_query_is_restricted_to_startup(self):
        query = "MPI_Get_library_version(text, &length);"
        guard = self.write("Input/MpiRuntime.H", query)
        self.assertFalse(check_repository(self.root))
        guard.write_text(query + "\nMPI_Barrier(comm);")
        self.write("Input/Other.cpp", query)
        findings = "\n".join(check_repository(self.root))
        self.assertIn("Other.cpp:1 route MPI_Get_library_version", findings)
        self.assertIn("MpiRuntime.H:2 route MPI_Barrier", findings)

    def test_mpi_lifecycle_and_shared_driver(self):
        entry = self.write(
            "Preprocess/preprocess.cpp", "amrex::Initialize(argc, argv);"
        )
        driver = self.write("CaseIO/Mpio.H", "pd::ReduceIntMax(failed);")
        self.assertFalse(check_repository(self.root))
        entry.write_text(
            "MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &mpi_thread_level);\n"
            "MPI_Abort(MPI_COMM_WORLD, 1);\nMPI_Finalize();"
        )
        driver.write_text("MPI_Allreduce(MPI_IN_PLACE, &failed);")
        findings = check_repository(self.root)
        for site in (
            "preprocess.cpp:1 route MPI_Init_thread",
            "preprocess.cpp:2 route MPI_Abort",
            "preprocess.cpp:3 route MPI_Finalize",
            "Mpio.H:1 route MPI_Allreduce",
        ):
            self.assertTrue(any(site in f for f in findings), findings)

    def test_optional_driver_and_native_device_calls(self):
        self.write("Output/GridCgns.cpp", "#include <cgnslib.h>\ncg_open(path);")
        self.write("Input/DeviceTelemetry.H", "cudaGetDeviceProperties(p, d);")
        self.write("Solver/Read.H", '// cg_close(f);\n"cudaMalloc()";')
        self.write(
            "Output/Series.cpp", "#include <cgnslib.h>\ncg_close(f);\ncudaFree(p);"
        )
        findings = [f for f in check_repository(self.root) if " isolate " in f]
        self.assertEqual(len(findings), 3, findings)
        self.assertTrue(all("Series.cpp" in f for f in findings))

    def test_preprocess_mpi_boundaries(self):
        self.writer.write_text(
            "MPI_Comm comm; // MPI_Barrier(comm);\n"
            'auto text = "MPI_Send()"; pd::ReduceLongSum(n);'
        )
        driver = self.write("CaseIO/Mpio.H", "pd::ReduceIntMax(failed);")
        archive = self.write("CaseIO/Hdf5Archive.cpp", "pd::Gather(stats);")
        checksum = self.write(
            "Case/ArchiveCollectives.H",
            "pd::ReduceIntSum(bits);",
        )
        self.assertFalse(check_repository(self.root))
        checksum.write_text("#ifdef AMREX_USE_GPU\nMPI_Allreduce(&word);\n#endif")
        driver.write_text(driver.read_text() + "\nMPI_Query_thread(&level);")
        archive.write_text(
            archive.read_text() + "\nMPI_Bcast(info.data());\nMPI_Allreduce(&local);"
        )
        self.writer.write_text("BL_MPI_REQUIRE(MPI_Reduce /* test */\n(data));")
        self.write("Sampling/SurfaceSupport.cpp", "::MPI_Send(data);")
        self.write("Sampling/SolidSurface.H", "MPI_Alltoallv(data);")
        self.write("Output/SurfaceSeries.cpp", "MPI_Query_thread(&level);")
        self.write("Case/PeerPayload.H", "PMPI_Recv(data);")
        self.write("Input/Session.cpp", "MPI_Init_thread();")
        findings = check_repository(self.root)
        for site in (
            "Mpio.H:2 route MPI_Query_thread",
            "Hdf5Archive.cpp:2 route MPI_Bcast",
            "Hdf5Archive.cpp:3 route MPI_Allreduce",
            "Writer.H:1 route MPI_Reduce",
            "SurfaceSupport.cpp:1 route MPI_Send",
            "SolidSurface.H:1 route MPI_Alltoallv",
            "SurfaceSeries.cpp:1 route MPI_Query_thread",
            "PeerPayload.H:1 route PMPI_Recv",
            "Session.cpp:1 route MPI_Init_thread",
            "ArchiveCollectives.H:2 route MPI_Allreduce",
        ):
            self.assertTrue(any(site in f for f in findings), findings)

    def test_native_storage_and_communication_boundaries(self):
        fwh = self.root / "Postprocess" / "FWH"
        fwh.mkdir(parents=True)
        pack = fwh / "Pack.cpp"
        pack.write_text('#include "RepairImage.H"')
        self.write("CaseIO/RepairImage.H")
        self.write("CaseIO/RepairImage.cpp", '#include "Mpio.H"\nH5Ocopy(a, b);')
        self.write("CaseIO/Mpio.H", "#include <hdf5.h>\nH5Fopen(file);")
        self.write("CaseIO/Hdf5Storage.H", "hid_t file;")
        self.write("CaseIO/ParallelSeries.H", '#include "ArchiveIO.H"')
        self.write("CaseIO/ArchiveIO.H")
        self.write(
            "CaseIO/ParallelSeries.cpp", '#include "Hdf5Storage.H"\nH5free_memory(s);'
        )
        self.write("Output/SurfaceSeries.cpp", '#include "ParallelSeries.H"')
        self.assertFalse(check_repository(self.root))
        (fwh.parent / "Other.cpp").write_text("auto open = &H5Fopen;")
        pack.write_text('#include "../../Source/CaseIO/Mpio.H"\nH5Ocopy(a, b);')
        (fwh / "Kernels.cpp").write_text("H5Dread(d);\nMPI_Wait(req);")
        self.write("Solver/Metrics.H", "MPI_Allreduce(data);")
        self.write("IBM/Plan.H", "MPI_Alltoallv(req);")
        self.write("Application/Recovery.cpp", "MPI_Test(req);")
        self.write("Output/NewWriter.cpp", "H5Dwrite(d);")
        findings = "\n".join(check_repository(self.root))
        for site in (
            "Metrics.H:1 route MPI_Allreduce",
            "Plan.H:1 route MPI_Alltoallv",
            "Recovery.cpp:1 route MPI_Test",
            "Pack.cpp:1 route HDF5 header",
            "Other.cpp:1 route HDF5 H5Fopen",
            "Pack.cpp:2 route HDF5 H5Ocopy",
            "Kernels.cpp:1 route HDF5 H5Dread",
            "Kernels.cpp:2 route MPI_Wait",
            "NewWriter.cpp:1 route HDF5 H5Dwrite",
        ):
            self.assertIn(site, findings)

    def test_native_storage_tokens_do_not_cross_caseio_boundary(self):
        for name, token in (
            ("CaseIO/BlockArchive.cpp", "H5Pclose(p)"),
            ("Output/Deleter.H", "Metadata<H5Sclose> handle;"),
            ("Sampling/Bypass.cpp", "auto read = &H5Dread;"),
            ("CaseIO/Bypass.cpp", "H5::DataSet dataset;"),
            ("CaseIO/ParallelSeries.H", "hid_t"),
            ("CaseIO/RepairImage.H", "hsize_t"),
            ("CaseIO/ArchiveIO.H", "herr_t"),
            ("Output/MeshFile.H", "hssize_t"),
            ("Output/SurfaceSeries.cpp", "H5G_info_t"),
            ("Output/VolumeOutput.cpp", "H5free_memory /* release */ (s)"),
            ("Output/ScientificFile.H", "H5T_NATIVE_DOUBLE"),
            ("Application/EbWallOutput.cpp", "H5T_NATIVE_INT32"),
        ):
            with self.subTest(name=name):
                unit = self.write(name, "// fixture\n" + token)
                (error,) = check_repository(self.root)
                self.assertIn(f"Source/{name}:2 route HDF5 ", error)
                unit.unlink()

    def test_native_storage_headers_remain_private(self):
        self.write("CaseIO/Mpio.H", "#include <hdf5.h>")
        self.cmake.write_text(
            CMAKE.replace(
                "Source/CaseIO/Package.H",
                "Source/CaseIO/Package.H Source/CaseIO/Mpio.H",
            )
        )
        self.assertEqual(
            check_repository(self.root),
            [
                "CPU install exposes private HDF5 header Mpio.H",
                "CUDA install exposes private HDF5 header Mpio.H",
            ],
        )

    def test_pack_and_independent_verifier(self):
        self.cmake.write_text(
            CMAKE
            + """\
target_sources(lbm3d_caseio PRIVATE Source/CaseIO/ParallelSeries.cpp Source/CaseIO/RepairImage.cpp)
add_executable(exaflow_fwh_pack Postprocess/FWH/Pack.cpp)
target_link_libraries(exaflow_fwh_pack PRIVATE lbm3d_caseio)
"""
        )
        tools = self.root / "Tools/verification"
        tools.mkdir(parents=True)
        (tools / "compare_state.cpp").write_text(
            '#include "../../Source/CaseIO/Mpio.H"\nMPI_Init(); H5Dread(d);'
        )
        config = tools / "CMakeLists.txt"
        config.write_text(
            "target_link_libraries(lbm3d_compare_state PRIVATE MPI::MPI_C HDF5::HDF5)\n"
        )
        self.assertFalse(check_repository(self.root))
        self.cmake.write_text(
            self.cmake.read_text()
            + "target_sources(exaflow_fwh_pack PRIVATE Source/CaseIO/RepairImage.cpp)\n"
        )
        config.write_text(
            "target_link_libraries(lbm3d_compare_state PRIVATE lbm3d_caseio)"
        )
        findings = "\n".join(check_repository(self.root))
        self.assertIn(
            "exaflow_fwh_pack compiles Source/CaseIO/RepairImage.cpp", findings
        )
        self.assertIn(
            "lbm3d_compare_state links forbidden target lbm3d_caseio", findings
        )

    def test_direct_advance_and_hdf5_bypass(self):
        for name, text, reason in (
            ("Sampling/Read.cpp", "level -> AdvanceOneStep (p);", "cannot advance AA"),
            ("Output/Write.cu", "flow.AdvanceAA();", "cannot advance AA"),
            ("Output/Series.H", "LBM3D::AdvanceOneStep();", "cannot advance AA"),
            ("Sampling/View.H", '# include "io/hdf5.h"', "route HDF5"),
            ("Sampling/View.H", '#include /* route */ "hdf5.h"', "route HDF5"),
            ("Solver/Read.H", "/* comment */ #include <H5Cpp.h>", "route HDF5"),
            ("LBM3D/Kernel.cpp", "#include <H5Cpp.h>", "route HDF5"),
            ("Application/Save.cpp", "#include <hdf5_hl.h>", "route HDF5"),
            ("Output/Write.cpp", "#include <H5Dpublic.h>", "route HDF5"),
            ("CaseIO/BlockArchive.cpp", '#include "Mpio.H"', "route HDF5"),
            ("CaseIO/ParallelSeries.H", '#include "Hdf5Storage.H"', "route HDF5"),
            ("Output/SurfaceSeries.cpp", "#include <../CaseIO/Mpio.H>", "route HDF5"),
        ):
            with self.subTest(name=name):
                path = self.write(name, "// fixture\n" + text)
                findings = check_repository(self.root)
                self.assertTrue(
                    any(f"Source/{name}:2 " in f and reason in f for f in findings),
                    findings,
                )
                path.unlink()

    def test_observer_read_access_and_non_code(self):
        self.write("CaseIO/Hdf5Archive.cpp", "#include <hdf5.h>")
        self.write("CaseIO/ParallelSeries.cpp", '#include "hdf5_hl.h"')
        self.write("Solver/Advance.cpp", "level.AdvanceOneStep();")
        self.write(
            "Sampling/View.H",
            r"""
            // level.AdvanceAA();
            /* flow.AdvanceOneStep();
            #include "hdf5.h"
            hid_t file = H5Fopen(path);
            */
            auto doc = R"cpp(
            #include <H5Cpp.h>
            #include <Mpio.H>
            H5free_memory(s); H5T_NATIVE_UINT8
            level->AdvanceAA();
            )cpp";
            auto label = "text \"state.AdvanceOneStep()\"";
            auto time = level.TimeStep();
            """,
        )
        self.assertEqual(check_repository(self.root), [])

    def test_imports_and_installation_use_the_same_active_includes(self):
        self.write("LBM3D/Private.H")
        self.core.write_text(
            '/*\n#include "SingleLevelDriver.H"\n*/\n'
            'auto example = R"doc(\n#include <Private.H>\n)doc";\n'
        )
        self.assertEqual(check_repository(self.root), [])

        self.core.write_text(
            '#include /* layer */ "SingleLevelDriver.H"\n'
            "/* local */ # include <Private.H>\n"
        )
        self.assertEqual(
            check_repository(self.root),
            [
                "Source/LBM3D/Core.H includes SingleLevelDriver.H from forbidden module Solver",
                "CUDA installed Source/LBM3D/Core.H includes uninstalled Source/Solver/SingleLevelDriver.H",
                "CUDA installed Source/LBM3D/Core.H includes uninstalled Source/LBM3D/Private.H",
            ],
        )

    def test_application_uses_point_layout(self):
        self.write("Sampling/PointLayout.H")
        self.write("Application/RunDiagnostics.H", "#include <PointLayout.H>")
        self.assertEqual(check_repository(self.root), [])
        for header in ("PointGather.H", "SamplePointPlan.H"):
            with self.subTest(header=header):
                self.write(f"Sampling/{header}")
                self.write("Application/RunDiagnostics.H", f'#include "{header}"')
                findings = check_repository(self.root)
                self.assertEqual(len(findings), 1)
                self.assertIn("PointLayout.H", findings[0])

    def test_fwh_public_types_and_direction(self):
        self.write("Model/CaseRegion.H")
        self.write("Solver/MultiRegionDriver.H", "#include <CaseRegion.H>")
        self.write("Application/JointSurfacePlan.H", "#include <CaseRegion.H>")
        self.cmake.write_text(
            CMAKE
            + """
add_library(lbm3d_fwh Source/Application/JointSurfacePlan.cpp
            Source/Output/SurfaceSeries.cpp Source/Sampling/SurfelSampler.cpp)
target_link_libraries(lbm3d_fwh PUBLIC lbm3d_caseio lbm3d_solver)
target_link_libraries(exaflow_objects PUBLIC lbm3d_fwh)
"""
        )
        self.assertEqual(check_repository(self.root), [])
        self.write("Solver/Other.H", "#include <CaseRegion.H>")
        self.write("Application/RunPlan.H")
        self.write("Application/JointSurfacePlan.cpp", "#include <RunPlan.H>")
        self.cmake.write_text(
            self.cmake.read_text()
            + """
target_link_libraries(lbm3d_solver PRIVATE LBM3D::fwh)
target_link_libraries(lbm3d_fwh PRIVATE lbm3d_ibm)
"""
        )
        errors = "\n".join(check_repository(self.root))
        for match in (
            "Other.H includes CaseRegion.H",
            "forbidden target exaflow",
            "lbm3d_solver links forbidden target lbm3d_fwh",
            "lbm3d_fwh links forbidden target lbm3d_ibm",
        ):
            self.assertIn(match, errors)

    def test_cpu_append_does_not_leak_into_cuda(self):
        self.assertEqual(
            installed_header_sets(self.root),
            ([{self.package, self.writer}, {self.package, self.core}], []),
        )
        self.assertEqual(check_repository(self.root), [])

    def test_sampling_and_output_are_independent_of_application(self):
        self.write("Application/RunPlan.H")
        self.write("Output/ScientificFile.H")
        for owner, dependency, header in (
            ("Sampling", "Output", "ScientificFile.H"),
            ("Sampling", "Application", "RunPlan.H"),
            ("Output", "Application", "RunPlan.H"),
        ):
            with self.subTest(owner=owner, dependency=dependency):
                path = self.write(f"{owner}/Adapter.cpp", f'#include "{header}"')
                self.assertEqual(
                    check_repository(self.root),
                    [
                        f"Source/{owner}/Adapter.cpp includes {header} from forbidden module {dependency}"
                    ],
                )
                path.unlink()

    def test_private_device_archive_is_an_application_target(self):
        self.cmake.write_text(
            CMAKE
            + """
add_library(exaflow_runtime STATIC)
target_link_libraries(exaflow_runtime PRIVATE exaflow_diagnostics lbm3d_caseio)
target_link_libraries(exaflow PRIVATE exaflow_runtime)
target_link_libraries(lbm3d_kernel PRIVATE exaflow_runtime)
target_link_libraries(exaflow_runtime PRIVATE lbm3d_caseio_writer)
"""
        )
        self.assertEqual(
            check_repository(self.root),
            [
                "CMakeLists.txt: lbm3d_kernel links forbidden target exaflow_runtime",
                "CMakeLists.txt: exaflow links forbidden target lbm3d_caseio_writer",
            ],
        )

    def test_core_must_not_depend_on_driver(self):
        self.write("LBM3D/Advance.cpp", '#include "../Solver/SingleLevelDriver.H"')
        self.assertEqual(
            check_repository(self.root),
            [
                "Source/LBM3D/Advance.cpp includes ../Solver/SingleLevelDriver.H "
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

    def test_split_directories_reject_reverse_imports(self):
        self.write("Solver/FixedHierarchyDriver.H")
        self.write("Solver/CompositeMetricsPlan.H")
        self.write("Refinement/CoarseFineInterface.H")
        self.write("CaseIO/CasePackageWriter.H")
        for source, include, owner, dependency in (
            (
                "Solver/SingleLevelDriver.cpp",
                "FixedHierarchyDriver.H",
                "lbm3d_solver",
                "lbm3d_hierarchy",
            ),
            (
                "Solver/SingleLevelDriver.H",
                "CompositeMetricsPlan.H",
                "lbm3d_solver",
                "lbm3d_hierarchy",
            ),
            (
                "Solver/New.cpp",
                "../Refinement/CoarseFineInterface.H",
                "lbm3d_solver",
                "lbm3d_hierarchy",
            ),
            (
                "CaseIO/New.cpp",
                "CasePackageWriter.H",
                "lbm3d_caseio",
                "lbm3d_caseio_writer",
            ),
            (
                "Application/run.cpp",
                "CasePackageWriter.H",
                "exaflow",
                "lbm3d_caseio_writer",
            ),
        ):
            with self.subTest(source=source):
                path = self.write(source, f'#include "{include}"')
                self.assertEqual(
                    check_repository(self.root),
                    [
                        f"Source/{source} ({owner}) includes {include} from forbidden target {dependency}"
                    ],
                )
                path.unlink()

    def test_split_directories_allow_base_reuse_and_test_hooks(self):
        self.write("Solver/CoveredCellPlan.H")
        self.write("Solver/CompositeMetrics.cpp", '#include "CoveredCellPlan.H"')
        self.write("Refinement/CoarseFineInterface.H")
        self.write(
            "Solver/FixedHierarchyDriver.cpp", "#include <CoarseFineInterface.H>"
        )
        self.write("CaseIO/CasePackageWriter.H", '#include "Package.H"')
        self.write("Preprocess/preprocess.cpp", "#include <CasePackageWriter.H>")
        self.cmake.write_text(
            CMAKE
            + """\
add_library(lbm3d_solver STATIC Source/Solver/SingleLevelDriver.cpp)
add_library(lbm3d_hierarchy STATIC Source/Solver/CompositeMetrics.cpp
    Source/Solver/FixedHierarchyDriver.cpp Source/Refinement/CoarseFineInterface.cpp)
add_library(lbm3d_caseio_writer STATIC Source/CaseIO/CasePackageWriter.cpp)
target_sources(lbm3d_caseio PRIVATE Source/CaseIO/Hdf5Archive.cpp)
add_executable(exaflow_preprocess Source/Preprocess/preprocess.cpp)
if (LBM_ENABLE_TEST_HOOKS)
    target_sources(lbm3d_kernel PRIVATE Tests/Core/MpiProfile.cpp)
    target_sources(exaflow PRIVATE Tests/Core/StateStream.cpp
        Tests/PackageConsumer/VelocityObserver.cpp)
endif()
add_executable(lbm3d_contract EXCLUDE_FROM_ALL Source/Application/run.cpp)
message("target_sources(lbm3d_solver PRIVATE Source/Application/run.cpp)")
"""
        )
        self.assertEqual(check_repository(self.root), [])

    def test_compiling_sources_directly_cannot_bypass_target_boundaries(self):
        self.cmake.write_text(
            CMAKE
            + """\
add_library(lbm3d_solver STATIC Source/Solver/FixedHierarchyDriver.cpp)
add_executable(exaflow Source/Application/run.cpp Source/Solver/SingleLevelDriver.cpp)
target_sources(lbm3d_hierarchy PRIVATE Source/Solver/New.cpp)
"""
        )
        backend = self.root / "cmake" / "Backend.cmake"
        backend.parent.mkdir()
        backend.write_text(
            """\
target_sources(lbm3d_caseio PRIVATE
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/Source/CaseIO/EbPackageWriter.cpp>")
target_sources(lbm3d_solver PRIVATE "Source/Solver/SingleLevelDriver.cpp;Source/Solver/../Application/run.cpp")
target_sources(lbm3d_solver PRIVATE Tests/Core/NewHook.cpp)
"""
        )
        self.assertEqual(
            check_repository(self.root),
            [
                "CMakeLists.txt: lbm3d_solver compiles Source/Solver/FixedHierarchyDriver.cpp (expected lbm3d_hierarchy)",
                "CMakeLists.txt: exaflow compiles Source/Solver/SingleLevelDriver.cpp (expected lbm3d_solver)",
                "CMakeLists.txt: lbm3d_hierarchy compiles Source/Solver/New.cpp (expected lbm3d_solver)",
                "cmake/Backend.cmake: lbm3d_caseio compiles Source/CaseIO/EbPackageWriter.cpp (expected lbm3d_caseio_writer)",
                "cmake/Backend.cmake: lbm3d_solver compiles Source/Solver/../Application/run.cpp (expected exaflow)",
                "cmake/Backend.cmake: lbm3d_solver compiles Tests/Core/NewHook.cpp (expected an explicitly registered source)",
            ],
        )

    def test_record_exchange_is_independent_of_stl(self):
        self.write("Preprocess/StlSurface.H")
        transport = self.write("Preprocess/DistributedRecords.H")
        self.write(
            "Preprocess/DistributedSurfaceValidation.cpp",
            '#include "DistributedRecords.H"',
        )
        self.assertEqual(check_repository(self.root), [])
        transport.write_text('#include "StlSurface.H"')
        (error,) = check_repository(self.root)
        self.assertIn("DistributedRecords.H", error)
        self.assertIn("lbm3d_stl", error)

    def test_preprocess_case_libraries_and_standalone_layout_tool(self):
        backend = self.root / "cmake" / "PreprocessTargets.cmake"
        backend.parent.mkdir()
        allowed = """\
add_library(lbm3d_tgv3d_case STATIC Benchmarks/TGV3D/PreprocessCase.cpp)
add_library(lbm3d_square_duct_case STATIC Benchmarks/SquareDuct/PreprocessCase.cpp)
add_library(lbm3d_sphere3d_case STATIC Benchmarks/Sphere3D/PreprocessCase.cpp)
target_link_libraries(lbm3d_tgv3d_case PUBLIC lbm3d_caseio)
target_link_libraries(lbm3d_square_duct_case PUBLIC lbm3d_caseio)
target_link_libraries(lbm3d_sphere3d_case PUBLIC lbm3d_caseio)
target_link_libraries(exaflow_preprocess PRIVATE
    lbm3d_tgv3d_case lbm3d_square_duct_case lbm3d_sphere3d_case)
add_executable(lbm3d_layout Tools/amrex_layout.cpp)
target_link_libraries(lbm3d_layout PRIVATE AMReX::amrex_3d)
add_dependencies(exaflow_preprocess lbm3d_layout)
"""
        backend.write_text(allowed)
        self.assertEqual(check_repository(self.root), [])
        backend.write_text(
            allowed
            + """\
target_sources(lbm3d_tgv3d_case PRIVATE Source/Application/ModelOptions.cpp)
target_sources(lbm3d_square_duct_case PRIVATE Benchmarks/Sphere3D/PreprocessCase.cpp)
target_link_libraries(lbm3d_sphere3d_case PRIVATE lbm3d_input)
target_sources(lbm3d_layout PRIVATE Source/Preprocess/TaggedGrid.cpp)
target_link_libraries(lbm3d_layout PRIVATE LBM3D::caseio)
target_sources(lbm3d_solver PRIVATE Tools/amrex_layout.cpp)
"""
        )
        self.assertEqual(
            check_repository(self.root),
            [
                f"cmake/PreprocessTargets.cmake: {message}"
                for message in (
                    "lbm3d_tgv3d_case compiles Source/Application/ModelOptions.cpp (expected exaflow)",
                    "lbm3d_square_duct_case compiles Benchmarks/Sphere3D/PreprocessCase.cpp (expected lbm3d_sphere3d_case)",
                    "lbm3d_layout compiles Source/Preprocess/TaggedGrid.cpp (expected exaflow_preprocess)",
                    "lbm3d_solver compiles Tools/amrex_layout.cpp (expected lbm3d_layout)",
                    "lbm3d_sphere3d_case links forbidden target lbm3d_input",
                    "lbm3d_layout links forbidden target lbm3d_caseio",
                )
            ],
        )

    def test_alias_and_conditional_links_in_backend_file(self):
        self.cmake.write_text(CMAKE + "add_library(Flow ALIAS lbm3d_solver)\n")
        backend = self.root / "cmake" / "PreprocessTargets.cmake"
        backend.parent.mkdir()
        backend.write_text(
            """\
target_link_libraries(exaflow_preprocess PRIVATE
    lbm3d_caseio_writer # Keep the CPU and CUDA builds separate.
    "$<BUILD_INTERFACE:Flow>")
target_link_libraries(lbm3d_caseio INTERFACE LBM3D::ibm)
"""
        )
        self.assertEqual(
            check_repository(self.root),
            [
                "cmake/PreprocessTargets.cmake: exaflow_preprocess links forbidden target lbm3d_solver",
                "cmake/PreprocessTargets.cmake: lbm3d_caseio links forbidden target lbm3d_ibm",
            ],
        )

    def test_shared_application_objects_keep_ownership_checks(self):
        for target in ("exaflow_diagnostics", "exaflow_observers"):
            with self.subTest(target=target):
                self.cmake.write_text(
                    CMAKE + f"add_library({target} OBJECT Source/LBM3D/Advance.cpp)\n"
                )
                self.assertIn(
                    "exaflow compiles Source/LBM3D/Advance.cpp",
                    "\n".join(check_repository(self.root)),
                )

    def test_object_library_does_not_bypass_dependency_rules(self):
        self.cmake.write_text(
            CMAKE
            + """\
add_library(Postprocess OBJECT Source/Application/Result.cpp)
add_library(Ext::Post ALIAS Postprocess)
target_sources(lbm3d_solver PRIVATE "$<$<BOOL:1>:$<TARGET_OBJECTS:Ext::Post>>")
"""
        )
        self.assertEqual(
            check_repository(self.root),
            ["CMakeLists.txt: lbm3d_solver links forbidden target Postprocess"],
        )

    def test_lowercase_header_must_respect_module_boundaries(self):
        self.write("Application/private.h")
        self.write("LBM3D/advance.cuh", '#include "../Application/private.h"')
        self.assertEqual(
            check_repository(self.root),
            [
                "Source/LBM3D/advance.cuh includes ../Application/private.h from forbidden module Application"
            ],
        )

    def test_kernel_and_ibm_cannot_link_driver(self):
        for target in ("lbm3d_kernel", "lbm3d_ibm"):
            self.cmake.write_text(
                CMAKE + f"target_link_libraries({target} PRIVATE lbm3d_solver)\n"
            )
            self.assertEqual(
                check_repository(self.root),
                [f"CMakeLists.txt: {target} links forbidden target lbm3d_solver"],
            )

    def test_public_layers_and_external_consumers(self):
        self.cmake.write_text(
            CMAKE
            + """\
add_library(LBM3D::solver ALIAS lbm3d_solver)
target_link_libraries(lbm3d_kernel PUBLIC AMReX::amrex_3d) # lbm3d_ibm
target_link_libraries(lbm3d_solver PUBLIC lbm3d_kernel)
target_link_libraries(lbm3d_solver PRIVATE /opt/lbm3d_deps/libsupport.a)
target_link_libraries(lbm3d_hierarchy PUBLIC LBM3D::solver)
target_link_libraries(lbm3d_ibm PUBLIC lbm3d_kernel)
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
