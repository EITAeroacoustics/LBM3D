cmake_minimum_required(VERSION 3.25)

project(LBM3D VERSION 0.2.0 LANGUAGES C CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(LBM_DISTRIBUTION_FP32 "Store D3Q19 rest-equilibrium deviations in FP32" ON)
option(LBM_PREPROCESS_ONLY "Build only the MPI/OpenMP preprocessor" OFF)
option(LBM_CPU_SOLVER "Build the MPI/OpenMP solver instead of the CUDA solver" OFF)
if (LBM_PREPROCESS_ONLY AND LBM_CPU_SOLVER)
    message(FATAL_ERROR "LBM_CPU_SOLVER and LBM_PREPROCESS_ONLY are mutually exclusive")
endif ()
option(LBM_NATIVE_CASE_FIELDS "Pilot VisMF for CPU case fields when no HDF5 driver is specified" OFF)
option(LBM_NATIVE_AA_CHECKPOINT "Pilot AMReX integer FAB storage for ordinary FP32 AA checkpoints" OFF)
option(LBM_ENABLE_CGNS "Enable the optional 64-bit ADF CGNS volume writer and test reader" OFF)
option(LBM_ENABLE_TEST_HOOKS "Enable benchmark timing and FIFO field stream" OFF)

# AMReX invokes FindHDF5. With a static-only HDF5 config the default
# shared lookup can fall through to the compiler wrapper and a second MPI probe.
if (NOT DEFINED HDF5_USE_STATIC_LIBRARIES AND NOT HDF5_NO_FIND_PACKAGE_CONFIG_FILE
        AND (HDF5_DIR OR HDF5_ROOT OR DEFINED ENV{HDF5_DIR} OR DEFINED ENV{HDF5_ROOT}))
    find_package(HDF5 CONFIG QUIET COMPONENTS C)
    if (TARGET hdf5-static AND NOT TARGET hdf5-shared)
        set(HDF5_USE_STATIC_LIBRARIES ON)
    endif ()
endif ()
find_package(AMReX REQUIRED)
include(cmake/LBM3DBackend.cmake)
# Keep the standalone ADF implementation independent of the parallel HDF5
# used by CaseIO. Do not put an optional dependency on installed SDK targets.
if (LBM_ENABLE_CGNS)
    find_path(LBM_CGNS_INCLUDE_DIR NAMES cgnslib.h REQUIRED)
    find_library(LBM_CGNS_LIBRARY NAMES cgns REQUIRED)
    include(CheckCXXSourceCompiles)
    include(CMakePushCheckState)
    cmake_push_check_state(RESET)
    set(CMAKE_REQUIRED_INCLUDES "${LBM_CGNS_INCLUDE_DIR}")
    set(CMAKE_REQUIRED_LIBRARIES "${LBM_CGNS_LIBRARY}")
    unset(LBM_CGNS_COMPATIBLE CACHE)
    check_cxx_source_compiles([=[
        #include <cgnsconfig.h>
        #include <cgnslib.h>
        #if !defined(CG_BUILD_HDF5) || CG_BUILD_HDF5 || CGNS_VERSION < 3400
        #error Require CGNS 3.4+ standalone ADF
        #endif
        static_assert(sizeof(cgsize_t) == 8, "64-bit indices required");
        int main() { return cg_set_file_type(CG_FILE_ADF); }
    ]=] LBM_CGNS_COMPATIBLE)
    cmake_pop_check_state()
    if (NOT LBM_CGNS_COMPATIBLE)
        message(FATAL_ERROR "LBM_ENABLE_CGNS requires CGNS 3.4+ with 64-bit indices and ADF only")
    endif()
    add_library(CGNS::ADF UNKNOWN IMPORTED)
    set_target_properties(CGNS::ADF PROPERTIES
        IMPORTED_LOCATION "${LBM_CGNS_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${LBM_CGNS_INCLUDE_DIR}")
endif()

if (LBM_PREPROCESS_ONLY)
    set(LBM_PACKAGE_BACKEND OPENMP)
elseif (LBM_CPU_SOLVER)
    set(LBM_PACKAGE_BACKEND OPENMP_SOLVER)
else ()
    set(LBM_PACKAGE_BACKEND CUDA)
endif ()
lbm3d_backend_error("${LBM_PACKAGE_BACKEND}" _lbm3d_error)
if (_lbm3d_error)
    message(FATAL_ERROR "${_lbm3d_error}")
endif ()
find_package(Threads REQUIRED)
if (AMReX_CUDA)
    enable_language(CUDA)
    include(AMReXTargetHelpers)
else ()
    find_package(OpenMP REQUIRED)
endif ()

# CPU targets inherit OpenMP from AMReX::amrex_3d and use plain C++.
function(lbm3d_setup_target target)
    if (AMReX_CUDA)
        setup_target_for_cuda_compilation(${target})
    endif ()
endfunction()

# Match CUDA host geometry when rebuilding FW-H weights and comparing
# nearly equidistant wall donors. Leave AA and IBM collision FMA enabled.
if (NOT AMReX_CUDA AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_property(SOURCE Source/Sampling/SurfaceSupport.cpp
        Source/IBM/WallVelocityPlan.cpp APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
endif ()

# One opt-in source exercises host and device execution without linking
# the production solver, or adding CUDA to the CPU preprocessor.
add_executable(lbm3d_backend_probe EXCLUDE_FROM_ALL Tests/Core/backend_probe.cpp)
target_link_libraries(lbm3d_backend_probe PRIVATE AMReX::amrex_3d)
target_include_directories(lbm3d_backend_probe PRIVATE Source/LBM3D Source/Model)
target_compile_features(lbm3d_backend_probe PRIVATE cxx_std_20)
target_compile_definitions(lbm3d_backend_probe PRIVATE LBM_DISTRIBUTION_FP32=1)
if (AMReX_CUDA)
    target_include_directories(lbm3d_backend_probe PRIVATE Source/Input)
    setup_target_for_cuda_compilation(lbm3d_backend_probe)
endif ()

add_library(lbm3d_input STATIC
    Source/Input/FilePlan.cpp
    Source/Input/UserInput.cpp
    Source/Input/InputSession.cpp)
target_include_directories(lbm3d_input PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/Source/Input)
set_property(SOURCE Source/Output/SurfaceSeries.cpp APPEND PROPERTY COMPILE_DEFINITIONS LBM_VERSION="${PROJECT_VERSION}")
target_compile_definitions(lbm3d_input PRIVATE LBM_VERSION="${PROJECT_VERSION}")
target_link_libraries(lbm3d_input PRIVATE AMReX::amrex_3d)
lbm3d_setup_target(lbm3d_input)
install(DIRECTORY Examples/Assembly Examples/UniformFlow Examples/ChannelWMLES
    Examples/WallComparison
    DESTINATION ${CMAKE_INSTALL_DATADIR}/exaflow COMPONENT Runtime
    PATTERN "perturbed.inputs" EXCLUDE PATTERN "W22" EXCLUDE)
install(FILES Examples/README.md Examples/Units.html Examples/RunReport.html Examples/InputNames.md Examples/InputMapping.md
    DESTINATION ${CMAKE_INSTALL_DATADIR}/exaflow COMPONENT Runtime)

add_library(lbm3d_caseio STATIC
    Source/CaseIO/CasePackage.cpp
    Source/CaseIO/EbPackage.cpp
    Source/CaseIO/BlockArchive.cpp
    Source/CaseIO/FieldArchive.cpp
    Source/CaseIO/Hdf5Archive.cpp
    Source/CaseIO/ParallelSeries.cpp
    Source/CaseIO/SpongePackage.cpp
    Source/CaseIO/SurfaceSupportArchive.cpp
    Source/CaseIO/SurfelPackage.cpp)
add_library(LBM3D::caseio ALIAS lbm3d_caseio)
set_target_properties(lbm3d_caseio PROPERTIES EXPORT_NAME caseio)
target_include_directories(lbm3d_caseio PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/Source/CaseIO>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/Source/Case>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/Source/Model>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/lbm3d>)
target_link_libraries(lbm3d_caseio PUBLIC AMReX::amrex_3d)
set(lbm3d_caseio_headers
    Source/CaseIO/ArchiveDriver.H
    Source/Case/BodyRegion.H
    Source/Case/CaseData.H
    Source/Model/NumericalModel.H
    Source/Model/D3Q19.H
    Source/Model/LatticeShift.H
    Source/Model/BodyForce.H
    Source/Model/BoundaryConditions.H
    Source/Model/BoundaryGridValidation.H
    Source/Model/SpongeData.H
    Source/Model/SpongeLayout.H
    Source/Case/ReflectedTransportData.H
    Source/Case/EbTransportData.H
    Source/Case/SurfelData.H
    Source/Model/CaseRegion.H
    Source/CaseIO/CasePackage.H
    Source/CaseIO/EbPackage.H
    Source/CaseIO/SpongePackage.H
    Source/CaseIO/SurfelPackage.H)
if (LBM_PREPROCESS_ONLY)
    target_sources(lbm3d_caseio PRIVATE Source/CaseIO/RepairImage.cpp)
    add_library(lbm3d_caseio_writer STATIC
        Source/CaseIO/CasePackageWriter.cpp
        Source/CaseIO/EbPackageWriter.cpp
        Source/CaseIO/SpongePackageWriter.cpp
        Source/CaseIO/SurfelBoxWriter.cpp)
    target_compile_definitions(lbm3d_caseio_writer PRIVATE
        LBM_NATIVE_CASE_FIELDS=$<BOOL:${LBM_NATIVE_CASE_FIELDS}>)
    add_library(LBM3D::caseio_writer ALIAS lbm3d_caseio_writer)
    set_target_properties(lbm3d_caseio_writer PROPERTIES EXPORT_NAME caseio_writer)
    target_link_libraries(lbm3d_caseio_writer PUBLIC lbm3d_caseio Threads::Threads)
    target_include_directories(lbm3d_caseio_writer PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess>)
    target_link_libraries(lbm3d_caseio_writer PUBLIC OpenMP::OpenMP_CXX)
    list(APPEND lbm3d_caseio_headers
        Source/CaseIO/CasePackageWriter.H
        Source/CaseIO/EbPackageWriter.H
        Source/CaseIO/SpongePackageWriter.H
        Source/CaseIO/SurfelBoxWriter.H
        Source/Preprocess/InitialMacroWriter.H
        Source/Preprocess/PreprocessCase.H
        Source/Model/RefinedLevelInput.H
        Source/Preprocess/SurfelTypes.H)
    include(cmake/PreprocessTargets.cmake)
    add_executable(lbm3d_pgram_geometry EXCLUDE_FROM_ALL
        Tests/SlidingInterface/PgramGeometry.cpp)
    target_include_directories(lbm3d_pgram_geometry PRIVATE Source/SlidingInterface)
    target_compile_features(lbm3d_pgram_geometry PRIVATE cxx_std_17)
    if (AMReX_EB)
        add_executable(lbm3d_pgram_eb_reference EXCLUDE_FROM_ALL
            Tests/SlidingInterface/PgramEbReference.cpp Source/Preprocess/EbTransport.cpp)
        target_include_directories(lbm3d_pgram_eb_reference PRIVATE
            Source/SlidingInterface Source/Case Source/Model Tests/Preprocess)
        target_link_libraries(lbm3d_pgram_eb_reference PRIVATE lbm3d_distributed_records)
    endif ()
    add_executable(lbm3d_pgram_revolution EXCLUDE_FROM_ALL
        Tests/SlidingInterface/PgramRevolution.cpp)
    target_include_directories(lbm3d_pgram_revolution PRIVATE
        Source/SlidingInterface Source/LBM3D Source/Model)
    target_link_libraries(lbm3d_pgram_revolution PRIVATE AMReX::amrex_3d)
    if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Tests/FWH/P3Archive.cpp")
        # The producer must compile without MPI, HDF5 or AMReX headers.
        add_library(fwh_frame_contract OBJECT EXCLUDE_FROM_ALL Tests/FWH/P3Archive.cpp)
        target_include_directories(fwh_frame_contract PRIVATE Source/Output Source/Sampling)
        target_compile_definitions(fwh_frame_contract PRIVATE FRAME_ONLY)
        set_target_properties(fwh_frame_contract PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED YES)
        add_executable(fwh_archive_contract EXCLUDE_FROM_ALL
            Tests/FWH/P3Archive.cpp Source/Output/SurfaceSeries.cpp)
        target_include_directories(fwh_archive_contract PRIVATE Source/Output Source/LBM3D Source/Sampling Source/Input)
        target_compile_features(fwh_archive_contract PRIVATE cxx_std_20)
        target_link_libraries(fwh_archive_contract PRIVATE lbm3d_caseio Threads::Threads)
        target_compile_options(fwh_archive_contract PRIVATE -UNDEBUG)
        if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
            target_link_options(fwh_archive_contract PRIVATE "LINKER:--wrap=H5Awrite")
        endif ()
        add_dependencies(fwh_archive_contract fwh_frame_contract)
    endif ()
    add_executable(read_grid_formats EXCLUDE_FROM_ALL Tests/Core/read_grid_formats.cpp)
    target_compile_features(read_grid_formats PRIVATE cxx_std_20)
    target_link_libraries(read_grid_formats PRIVATE AMReX::amrex_3d)
    if (LBM_ENABLE_CGNS)
        target_compile_definitions(read_grid_formats PRIVATE LBM_ENABLE_CGNS=1)
        target_link_libraries(read_grid_formats PRIVATE CGNS::ADF)
    endif()
    add_executable(lbm3d_mesh_field_contract EXCLUDE_FROM_ALL Tests/Core/mesh_field_contract.cpp)
    target_include_directories(lbm3d_mesh_field_contract PRIVATE Source/Output Source/Input Source/LBM3D)
    target_link_libraries(lbm3d_mesh_field_contract PRIVATE lbm3d_caseio)
    install(TARGETS lbm3d_caseio lbm3d_caseio_writer EXPORT LBM3DTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
    install(FILES ${lbm3d_caseio_headers}
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/lbm3d)
    include(cmake/ExportPackage.cmake)
    return()
endif ()
lbm3d_setup_target(lbm3d_caseio)

add_library(lbm3d_kernel STATIC
    Source/LBM3D/LBM3D.cpp
    Source/LBM3D/InitializeState.cpp
    Source/LBM3D/AAWorkPlan.cpp
    Source/LBM3D/AdvanceAA.cpp
    Source/LBM3D/OpenBoundary.cpp
    Source/LBM3D/ChannelWall.cpp
    Source/LBM3D/ReflectingBoundary.cpp
    Source/LBM3D/HaloExchange.cpp
    Source/LBM3D/HaloExchangePlan.cpp)
add_library(LBM3D::kernel ALIAS lbm3d_kernel)
set_target_properties(lbm3d_kernel PROPERTIES EXPORT_NAME kernel)
target_link_libraries(lbm3d_kernel PUBLIC AMReX::amrex_3d)
# AA and all consumers of its inline collision routines (including IBM)
# need the same contraction policy. Keep portable builds available.
if (LBM_CPU_SOLVER)
    if (CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$" AND NOT CMAKE_CROSSCOMPILING)
        include(CheckCXXSourceRuns)
        include(CMakePushCheckState)
        cmake_push_check_state(RESET)
        set(CMAKE_REQUIRED_FLAGS "-mfma -ffp-contract=fast")
        check_cxx_source_runs([=[
            int main() { return __builtin_cpu_supports("fma") ? 0 : 1; }
        ]=] LBM_HOST_FMA)
        cmake_pop_check_state()
    endif ()
    option(LBM_CPU_FMA "Require an FMA-capable x86 CPU at runtime" ${LBM_HOST_FMA})
    if (LBM_CPU_FMA)
        if (NOT LBM_HOST_FMA)
            message(FATAL_ERROR "LBM_CPU_FMA requires native x86 hardware and compiler FMA support")
        endif ()
        target_compile_options(lbm3d_kernel PUBLIC
            "$<$<COMPILE_LANGUAGE:CXX>:-mfma;-ffp-contract=fast>")
    endif ()
endif ()
if (LBM_DISTRIBUTION_FP32)
    target_compile_definitions(lbm3d_kernel PUBLIC LBM_DISTRIBUTION_FP32=1)
else ()
    target_compile_definitions(lbm3d_kernel PUBLIC LBM_DISTRIBUTION_FP32=0)
endif ()
target_include_directories(lbm3d_kernel
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/Source/LBM3D>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/Source/Model>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/lbm3d>)
if (LBM_ENABLE_TEST_HOOKS)
    target_sources(lbm3d_kernel PRIVATE Tests/Core/MpiProfile.cpp)
    set_property(SOURCE Tests/Core/MpiProfile.cpp APPEND PROPERTY
        INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/Source/Input")
endif ()
lbm3d_setup_target(lbm3d_kernel)

add_library(lbm3d_solver STATIC
    Source/Solver/MultiRegionDriver.cpp
    Source/Solver/SingleLevelDriver.cpp
    Source/Solver/RunControl.cpp
    Source/Solver/PhysicalStateDiagnostics.cpp)
add_library(LBM3D::solver ALIAS lbm3d_solver)
set_target_properties(lbm3d_solver PROPERTIES EXPORT_NAME solver)
target_link_libraries(lbm3d_solver PUBLIC lbm3d_kernel)
target_include_directories(lbm3d_solver PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/Source/Solver>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/lbm3d>)
lbm3d_setup_target(lbm3d_solver)

add_library(lbm3d_hierarchy STATIC
    Source/Solver/FixedHierarchyDriver.cpp
    Source/Solver/CompositeMetrics.cpp
    Source/Refinement/CoarseFineExchange.cpp
    Source/Refinement/CoarseFineInterfacePlan.cpp
    Source/Refinement/CoarseFineInterface.cpp)
add_library(LBM3D::hierarchy ALIAS lbm3d_hierarchy)
set_target_properties(lbm3d_hierarchy PROPERTIES EXPORT_NAME hierarchy)
target_link_libraries(lbm3d_hierarchy PUBLIC lbm3d_solver)
target_include_directories(lbm3d_hierarchy PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Refinement)
lbm3d_setup_target(lbm3d_hierarchy)

add_library(lbm3d_ibm STATIC
    Source/IBM/CompositeFluidVolumeCorrection.cpp
    Source/IBM/CurvedWall.cpp
    Source/IBM/WallVelocityPlan.cpp
    Source/IBM/WallReturn.cpp
    Source/IBM/PressurePlan.cpp
    Source/IBM/PostCollisionCellSampler.cpp
    Source/IBM/ReflectedPopulationGather.cpp
    Source/IBM/ReflectedPopulationGpu.cpp
    Source/IBM/ReflectedTargetRoutes.cpp
    Source/IBM/ReflectedTargetRows.cpp
    Source/IBM/ReflectedTargetWriter.cpp
    Source/IBM/ReflectedTransportCorrection.cpp
    Source/IBM/SurfelGpuSampler.cpp)
add_library(LBM3D::ibm ALIAS lbm3d_ibm)
set_target_properties(lbm3d_ibm PROPERTIES EXPORT_NAME ibm)
target_link_libraries(lbm3d_ibm PUBLIC lbm3d_kernel)
target_include_directories(lbm3d_ibm PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/Source/IBM>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/Source/Case>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/lbm3d>)
lbm3d_setup_target(lbm3d_ibm)

# Fixed and independent-region samplers share one archive and reconstruction
# implementation. No flow driver or fixture is required by an SDK consumer.
add_library(lbm3d_fwh STATIC
    Source/Application/CheckpointBlocks.cpp
    Source/Application/JointSurfacePlan.cpp
    Source/Output/SurfaceSeries.cpp
    Source/Sampling/SurfaceSupport.cpp
    Source/Sampling/SurfelSampler.cpp)
add_library(LBM3D::fwh ALIAS lbm3d_fwh)
set_target_properties(lbm3d_fwh PROPERTIES EXPORT_NAME fwh)
target_link_libraries(lbm3d_fwh PUBLIC lbm3d_solver lbm3d_caseio PRIVATE Threads::Threads)
target_include_directories(lbm3d_fwh PRIVATE
    Source/Input Source/Application Source/Sampling Source/Output)
target_compile_definitions(lbm3d_fwh PRIVATE
    LBM_ENABLE_TEST_HOOKS=$<BOOL:${LBM_ENABLE_TEST_HOOKS}>)
if (LBM_NATIVE_AA_CHECKPOINT)
    if (NOT LBM_DISTRIBUTION_FP32)
        message(FATAL_ERROR "Native AA checkpoint pilot requires FP32 distribution storage")
    endif()
    target_sources(lbm3d_fwh PRIVATE Source/Application/NativeCheckpoint.cpp)
    target_compile_definitions(lbm3d_fwh PRIVATE LBM_NATIVE_AA_CHECKPOINT=1)
endif()
lbm3d_setup_target(lbm3d_fwh)

# Shared by the application and T17. Keep the three hook-sensitive units
# separate so verification only needs a second copy of those sources.
add_library(exaflow_diagnostics OBJECT
    Source/Application/ModelOptions.cpp
    Source/Application/StateMetrics.cpp
    Source/Application/StateSummary.cpp
    Source/Output/SamplePlane.cpp
    Source/Output/ScientificOutput.cpp
    Source/Output/VolumeOutput.cpp
    Source/Output/GridPlotfile.cpp
    Source/Sampling/SamplePointPlan.cpp
    Source/Sampling/SamplePoints.cpp
    Source/Output/ProbeSeries.cpp)
add_library(exaflow_observers OBJECT
    Source/Application/RunDiagnostics.cpp
    Source/Application/DiagnosticOptions.cpp
    Source/Application/RunDiagnosticsInput.cpp)
target_link_libraries(exaflow_diagnostics PUBLIC lbm3d_input lbm3d_caseio lbm3d_hierarchy)
target_link_libraries(exaflow_observers PUBLIC lbm3d_input lbm3d_caseio lbm3d_hierarchy)
if (LBM_ENABLE_CGNS)
    target_sources(exaflow_diagnostics PRIVATE Source/Output/GridCgns.cpp)
    target_link_libraries(exaflow_diagnostics PUBLIC CGNS::ADF)
    # T17 can compile the observer source directly in a verification build.
    set_property(SOURCE Source/Application/DiagnosticOptions.cpp
        Source/Output/GridCgns.cpp Source/Output/VolumeOutput.cpp
        APPEND PROPERTY COMPILE_DEFINITIONS LBM_ENABLE_CGNS=1)
endif()
foreach(target IN ITEMS exaflow_diagnostics exaflow_observers)
    target_include_directories(${target} PRIVATE Source/Application Source/Sampling Source/Output)
    lbm3d_setup_target(${target})
endforeach()
target_compile_definitions(exaflow_diagnostics PRIVATE LBM_ENABLE_TEST_HOOKS=0)
target_compile_definitions(exaflow_observers PRIVATE
    LBM_ENABLE_TEST_HOOKS=$<BOOL:${LBM_ENABLE_TEST_HOOKS}>)
if (LBM_ENABLE_TEST_HOOKS)
    target_include_directories(exaflow_observers PRIVATE Tests/Core)
endif ()

add_library(exaflow_objects OBJECT
    Source/Application/GridMappingPlan.cpp
    Source/Application/Checkpoint.cpp
    Source/Application/RunPlan.cpp
    Source/Application/SurfacePlan.cpp
    Source/Application/PlanarProfile.cpp
    Source/Application/PackageInitialState.cpp
    Source/Application/SurfelRunAdapter.cpp
    Source/Application/EbWallOutput.cpp
    Source/Output/SurfelSurfaceDensity.cpp)
target_link_libraries(exaflow_objects PUBLIC lbm3d_fwh lbm3d_input lbm3d_caseio lbm3d_hierarchy lbm3d_ibm)
target_include_directories(exaflow_objects PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Application
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Sampling
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Output)
# The six axis-aligned cuts need only EB2's implicit surfaces. Never
# put the CPU installation's config headers on the CUDA include path.
if (NOT AMReX_EB)
    find_path(LBM_EB2_INCLUDE_DIR AMReX_EB2_IF_Plane.H
        HINTS ENV AMREX_EB2_INCLUDE_DIR "$ENV{CPU_AMREX}/include"
            "$ENV{CPU_AMREX}/../../../include"
        PATH_SUFFIXES Src/EB
        DOC "EB2 headers from the same AMReX release (CPU include or Src/EB)"
        REQUIRED)
    foreach(header EB2_IF_Base EB2_IF_Plane EB2_IF_Cylinder)
        configure_file("${LBM_EB2_INCLUDE_DIR}/AMReX_${header}.H"
            "${CMAKE_CURRENT_BINARY_DIR}/eb2-headers/AMReX_${header}.H" COPYONLY)
    endforeach()
    target_include_directories(exaflow_objects SYSTEM PRIVATE
        "${CMAKE_CURRENT_BINARY_DIR}/eb2-headers")
endif()
target_compile_definitions(exaflow_objects PRIVATE
    LBM_NATIVE_AA_CHECKPOINT=$<BOOL:${LBM_NATIVE_AA_CHECKPOINT}>
    LBM_ENABLE_TEST_HOOKS=$<BOOL:${LBM_ENABLE_TEST_HOOKS}>)
if (LBM_ENABLE_TEST_HOOKS)
    foreach(target lbm3d_kernel lbm3d_solver lbm3d_hierarchy lbm3d_ibm)
        target_compile_definitions(${target} PRIVATE LBM_ENABLE_TEST_HOOKS=1)
    endforeach()
    target_sources(exaflow_objects PRIVATE Tests/Core/StateStream.cpp
        Tests/PackageConsumer/VelocityObserver.cpp)
    target_include_directories(exaflow_objects PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/Tests/PackageConsumer
        ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Core)
endif ()
lbm3d_setup_target(exaflow_objects)
# ConfigEntry and the HDF5 trace wrappers are host-only. The region
# fixture supplies its own main and keeps its own CUDA link.
add_library(exaflow_config_entry OBJECT Source/Input/ConfigEntry.cpp)
target_link_libraries(exaflow_config_entry PRIVATE lbm3d_input AMReX::amrex_3d)
add_library(exaflow_parameters OBJECT Source/Application/SolverInput.cpp)
target_link_libraries(exaflow_parameters PRIVATE lbm3d_solver)
lbm3d_setup_target(exaflow_parameters)

# Resolve the complete solver device graph once. Launchers may replace
# the input constructor, but must not contribute relocatable device code.
add_library(exaflow_main OBJECT Source/Application/run.cpp)
target_link_libraries(exaflow_main PRIVATE lbm3d_input lbm3d_caseio lbm3d_hierarchy)
lbm3d_setup_target(exaflow_main)

# A static CUDA device link may have only order dependencies on archives.
# Stage the main object with explicit file dependencies so an archive update
# reruns nvlink without recompiling run.cpp or any application objects.
set(main_object "$<TARGET_OBJECTS:exaflow_main>")
if (AMReX_CUDA AND AMReX_GPU_RDC)
    set(main_object "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/exaflow_main.o")
    add_custom_command(OUTPUT "${main_object}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>"
        COMMAND "${CMAKE_COMMAND}" -E copy "$<TARGET_OBJECTS:exaflow_main>" "${main_object}"
        DEPENDS exaflow_main "$<TARGET_OBJECTS:exaflow_main>"
                lbm3d_input lbm3d_caseio lbm3d_kernel lbm3d_solver lbm3d_hierarchy
                lbm3d_ibm lbm3d_fwh AMReX::amrex_3d
        VERBATIM)
endif ()
add_library(exaflow_runtime STATIC "${main_object}")
target_link_libraries(exaflow_runtime
    PRIVATE exaflow_objects exaflow_diagnostics exaflow_observers exaflow_parameters
    PUBLIC lbm3d_input lbm3d_caseio)
if (AMReX_CUDA)
    setup_target_for_cuda_compilation(exaflow_runtime)
    set_target_properties(exaflow_runtime PROPERTIES LINKER_LANGUAGE CUDA
        CUDA_RESOLVE_DEVICE_SYMBOLS "${AMReX_GPU_RDC}")
endif ()
# Internal only. GNU thin archives reference the original objects in this build tree.
if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    execute_process(COMMAND "${CMAKE_AR}" --version OUTPUT_VARIABLE ar_version ERROR_QUIET)
    if (ar_version MATCHES "^GNU ar")
        set_property(TARGET exaflow_runtime PROPERTY STATIC_LIBRARY_OPTIONS --thin)
    endif ()
endif ()

add_executable(exaflow $<TARGET_OBJECTS:exaflow_config_entry>)
target_link_libraries(exaflow PRIVATE exaflow_runtime)
add_executable(lbm3d_solver_contract EXCLUDE_FROM_ALL Tests/Core/ContractInput.cpp)
target_link_libraries(lbm3d_solver_contract PRIVATE exaflow_runtime)
if (AMReX_CUDA)
    # AMReX.H needs the CUDA frontend, even for its host-only Initialize call.
    setup_target_for_cuda_compilation(lbm3d_solver_contract)
    set_target_properties(lbm3d_solver_contract PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
    set_target_properties(exaflow lbm3d_solver_contract PROPERTIES CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
endif ()
# Explicit test-only owner. No test input or code in the installed solver.
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Tests/FWH/p5/region_case.cpp")
    add_executable(fwh_region_case EXCLUDE_FROM_ALL
        Tests/FWH/p5/region_case.cpp $<TARGET_OBJECTS:exaflow_config_entry>)
    target_include_directories(fwh_region_case PRIVATE Source/Application)
    target_link_libraries(fwh_region_case PRIVATE exaflow_objects exaflow_diagnostics exaflow_observers exaflow_parameters)
    lbm3d_setup_target(fwh_region_case)
endif ()

if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Tests/FWH/p5/joint_case.cpp")
    add_executable(fwh_joint_case EXCLUDE_FROM_ALL
        Tests/FWH/p5/joint_case.cpp)
    target_include_directories(fwh_joint_case PRIVATE Source/Application Source/Sampling Source/Input)
    target_link_libraries(fwh_joint_case PRIVATE lbm3d_fwh)
    lbm3d_setup_target(fwh_joint_case)
endif ()
# Test-only host wrappers. Share the production device closure without
# reading generator-private link commands or modifying the installed launcher.
if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    function(lbm3d_add_io_trace target source)
        add_executable(${target} EXCLUDE_FROM_ALL
            $<TARGET_OBJECTS:exaflow_config_entry> ${source})
        target_link_libraries(${target} PRIVATE exaflow_runtime)
        if (AMReX_CUDA)
            set_target_properties(${target} PROPERTIES CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
        endif ()
        foreach(symbol IN LISTS ARGN)
            target_link_options(${target} PRIVATE "$<HOST_LINK:LINKER:--wrap=${symbol}>")
        endforeach()
    endfunction()
    lbm3d_add_io_trace(lbm3d_field_io_trace Tests/Core/field_io_trace.cpp
        H5Fcreate H5Fopen H5Dwrite H5Fflush H5Fclose MPI_Alltoall)
    if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Tests/FWH/P3Fault.cpp")
        lbm3d_add_io_trace(fwh_fault Tests/FWH/P3Fault.cpp
            H5Dcreate2 H5Sselect_hyperslab H5Dwrite H5Awrite H5Fflush H5Fclose)
    endif ()
    if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Tests/FWH/P3Traffic.cpp")
        lbm3d_add_io_trace(fwh_traffic Tests/FWH/P3Traffic.cpp
            H5Fopen H5Fclose H5Dopen2 H5Dread)
    endif ()
endif ()
if (LBM_ENABLE_TEST_HOOKS)
    add_subdirectory(Tools/verification)
    add_dependencies(exaflow lbm3d_compare_state)
    install(TARGETS exaflow RUNTIME DESTINATION verification/bin COMPONENT Verification)
    install(DIRECTORY Examples/SquareDuctScaling DESTINATION verification/share/exaflow COMPONENT Verification)
else()
    install(TARGETS exaflow RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT Runtime)
endif()

install(TARGETS lbm3d_fwh lbm3d_kernel lbm3d_solver lbm3d_hierarchy lbm3d_ibm lbm3d_caseio EXPORT LBM3DTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES
    Source/Application/JointSurfacePlan.H
    Source/Sampling/SurfaceData.H
    Source/Solver/MultiRegionDriver.H
    Source/Solver/SingleLevelDriver.H
    Source/Solver/FixedHierarchyDriver.H
    Source/Solver/CompositeMetrics.H
    Source/Solver/PhysicalStateDiagnostics.H
    Source/Solver/SolverParameters.H
    Source/LBM3D/Forcing.H
    Source/LBM3D/Collision.H
    Source/LBM3D/PhysicsParameters.H
    Source/LBM3D/RelaxationPolicy.H
    Source/LBM3D/EbWallParameters.H
    Source/LBM3D/WallLaw.H
    Source/LBM3D/Smagorinsky.H
    Source/LBM3D/Spalding.H
    Source/LBM3D/Distribution.H
    Source/LBM3D/Equilibrium.H
    Source/LBM3D/GridLayout.H
    Source/LBM3D/InitialStateWriter.H
    Source/LBM3D/ArrayCapacity.H
    Source/LBM3D/LBM3D.H
    Source/LBM3D/Moments.H
    Source/LBM3D/PhysicalPopulations.H
    Source/LBM3D/SpongeForceMask.H
    Source/LBM3D/PopulationStepCorrection.H
    Source/Sampling/StepObserver.H
    Source/LBM3D/EquilibriumSponge.H
    Source/LBM3D/CaseDefinition.H
    Source/IBM/CompositeFluidVolumeCorrection.H
    Source/IBM/WallObservation.H
    Source/IBM/ReflectedTransportCorrection.H
    ${lbm3d_caseio_headers}
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/lbm3d)
include(cmake/ExportPackage.cmake)

if (AMReX_CUDA)
    add_executable(lbm3d_p4_affine EXCLUDE_FROM_ALL Tests/FWH/P4Affine.cu)
    target_include_directories(lbm3d_p4_affine PRIVATE Source/Sampling)
    target_link_libraries(lbm3d_p4_affine PRIVATE AMReX::amrex_3d)
    setup_target_for_cuda_compilation(lbm3d_p4_affine)
endif ()

add_executable(lbm3d_lifecycle_contract EXCLUDE_FROM_ALL
    Tests/Core/lifecycle_contract.cpp
    $<TARGET_OBJECTS:exaflow_parameters>)
target_link_libraries(lbm3d_lifecycle_contract PRIVATE lbm3d_solver)
target_include_directories(lbm3d_lifecycle_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Application
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Sampling
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Output)
lbm3d_setup_target(lbm3d_lifecycle_contract)

add_executable(lbm3d_sparse_sponge_contract EXCLUDE_FROM_ALL
    Tests/Core/sparse_sponge_contract.cpp)
target_link_libraries(lbm3d_sparse_sponge_contract PRIVATE lbm3d_solver)
lbm3d_setup_target(lbm3d_sparse_sponge_contract)

# Research drivers are opt-in and stay outside the production solver.
function(lbm3d_pgram_driver name source)
    set(target lbm3d_pgram_${name})
    add_executable(${target} EXCLUDE_FROM_ALL Tests/SlidingInterface/Pgram${source}.cpp)
    target_include_directories(${target} PRIVATE Source/SlidingInterface)
    target_link_libraries(${target} PRIVATE ${ARGN})
    lbm3d_setup_target(${target})
endfunction()

lbm3d_pgram_driver(aligned Aligned lbm3d_solver)
lbm3d_pgram_driver(stator Stator lbm3d_solver)
target_include_directories(lbm3d_pgram_stator PRIVATE Source/Case)
lbm3d_pgram_driver(flow Flow AMReX::amrex_3d)
target_include_directories(lbm3d_pgram_flow PRIVATE Source/LBM3D Source/Model)
lbm3d_pgram_driver(eb_flow EbFlow lbm3d_ibm lbm3d_caseio lbm3d_hierarchy)
lbm3d_pgram_driver(parallel Parallel lbm3d_kernel lbm3d_caseio)
target_include_directories(lbm3d_pgram_parallel PRIVATE Source/Input)

add_executable(lbm3d_equilibrium_sponge_response EXCLUDE_FROM_ALL
    Tests/Core/equilibrium_sponge_response.cpp)
target_link_libraries(lbm3d_equilibrium_sponge_response PRIVATE
    lbm3d_solver lbm3d_caseio)
target_include_directories(lbm3d_equilibrium_sponge_response PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Core
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Application
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Sampling
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Output)
lbm3d_setup_target(lbm3d_equilibrium_sponge_response)

add_executable(lbm3d_sponge_force_exclusion EXCLUDE_FROM_ALL
    Tests/Core/sponge_force_exclusion.cpp)
target_link_libraries(lbm3d_sponge_force_exclusion PRIVATE lbm3d_solver)
lbm3d_setup_target(lbm3d_sponge_force_exclusion)

add_executable(lbm3d_oblique_sponge_response EXCLUDE_FROM_ALL
    Tests/Core/oblique_sponge_response.cpp)
target_link_libraries(lbm3d_oblique_sponge_response PRIVATE
    lbm3d_solver lbm3d_caseio)
target_include_directories(lbm3d_oblique_sponge_response PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Core)
lbm3d_setup_target(lbm3d_oblique_sponge_response)

add_executable(lbm3d_far_field_response EXCLUDE_FROM_ALL
    Tests/Core/far_field_response.cpp)
target_link_libraries(lbm3d_far_field_response PRIVATE
    lbm3d_solver lbm3d_caseio)
target_include_directories(lbm3d_far_field_response PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Core)
lbm3d_setup_target(lbm3d_far_field_response)

add_executable(lbm3d_multiface_sponge_response EXCLUDE_FROM_ALL
    Tests/Core/multiface_sponge_response.cpp)
target_link_libraries(lbm3d_multiface_sponge_response PRIVATE
    lbm3d_solver lbm3d_caseio)
target_include_directories(lbm3d_multiface_sponge_response PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Core)
lbm3d_setup_target(lbm3d_multiface_sponge_response)

add_executable(lbm3d_step_correction_contract EXCLUDE_FROM_ALL
    Tests/Core/step_correction_contract.cpp)
target_link_libraries(lbm3d_step_correction_contract PRIVATE
    lbm3d_caseio lbm3d_solver)
target_include_directories(lbm3d_step_correction_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Core)
lbm3d_setup_target(lbm3d_step_correction_contract)

add_executable(lbm3d_aa_double_buffer_contract EXCLUDE_FROM_ALL
    Tests/Core/aa_double_buffer_contract.cpp)
target_link_libraries(lbm3d_aa_double_buffer_contract PRIVATE
    lbm3d_caseio lbm3d_solver)
lbm3d_setup_target(lbm3d_aa_double_buffer_contract)

add_executable(lbm3d_smagorinsky_contract EXCLUDE_FROM_ALL
    Tests/Core/smagorinsky_contract.cpp)
target_link_libraries(lbm3d_smagorinsky_contract PRIVATE lbm3d_solver)
lbm3d_setup_target(lbm3d_smagorinsky_contract)

add_executable(lbm3d_channel_wmles EXCLUDE_FROM_ALL
    Benchmarks/ChannelWMLES/channel.cpp)
target_link_libraries(lbm3d_channel_wmles PRIVATE lbm3d_solver lbm3d_caseio)
lbm3d_setup_target(lbm3d_channel_wmles)

add_executable(lbm3d_spalding_contract EXCLUDE_FROM_ALL
    Tests/Core/spalding_contract.cpp)
target_link_libraries(lbm3d_spalding_contract PRIVATE lbm3d_solver)
lbm3d_setup_target(lbm3d_spalding_contract)

add_executable(lbm3d_wall_boundary_contract EXCLUDE_FROM_ALL
    Tests/Core/wall_boundary_contract.cpp
    $<TARGET_OBJECTS:exaflow_parameters>
    Tests/Core/StateStream.cpp)
target_link_libraries(lbm3d_wall_boundary_contract PRIVATE lbm3d_solver)
target_include_directories(lbm3d_wall_boundary_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Core
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Application
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Sampling
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Output)
lbm3d_setup_target(lbm3d_wall_boundary_contract)

add_executable(lbm3d_symmetry_mirror_contract EXCLUDE_FROM_ALL
    Tests/Core/symmetry_mirror_contract.cpp)
target_link_libraries(lbm3d_symmetry_mirror_contract PRIVATE lbm3d_solver)
lbm3d_setup_target(lbm3d_symmetry_mirror_contract)

add_executable(lbm3d_halo_exchange_contract EXCLUDE_FROM_ALL
    Tests/Core/halo_exchange_contract.cpp)
target_link_libraries(lbm3d_halo_exchange_contract PRIVATE lbm3d_solver)
lbm3d_setup_target(lbm3d_halo_exchange_contract)

add_executable(lbm3d_final_state_contract EXCLUDE_FROM_ALL
    Tests/Core/final_state_contract.cpp)
# The contract must remain hook-free even in a verification build.
if (LBM_ENABLE_TEST_HOOKS)
    get_target_property(observer_sources exaflow_observers SOURCES)
    target_sources(lbm3d_final_state_contract PRIVATE ${observer_sources})
else ()
    target_link_libraries(lbm3d_final_state_contract PRIVATE exaflow_observers)
endif ()
target_link_libraries(lbm3d_final_state_contract PRIVATE exaflow_diagnostics)
target_include_directories(lbm3d_final_state_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Application
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Sampling
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Output)
target_compile_definitions(lbm3d_final_state_contract PRIVATE LBM_ENABLE_TEST_HOOKS=0)
lbm3d_setup_target(lbm3d_final_state_contract)

add_executable(lbm3d_refinement_package_contract EXCLUDE_FROM_ALL
    Tests/Core/refinement_package_contract.cpp)
target_link_libraries(lbm3d_refinement_package_contract PRIVATE lbm3d_caseio)
lbm3d_setup_target(lbm3d_refinement_package_contract)

add_executable(lbm3d_refinement_level_contract EXCLUDE_FROM_ALL
    Tests/Core/refinement_level_contract.cpp)
target_link_libraries(lbm3d_refinement_level_contract PRIVATE
    lbm3d_caseio lbm3d_hierarchy)
target_include_directories(lbm3d_refinement_level_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Refinement)
lbm3d_setup_target(lbm3d_refinement_level_contract)

add_executable(lbm3d_composite_force_contract EXCLUDE_FROM_ALL
    Tests/Core/composite_force_contract.cpp)
target_link_libraries(lbm3d_composite_force_contract PRIVATE
    lbm3d_caseio lbm3d_hierarchy)
lbm3d_setup_target(lbm3d_composite_force_contract)

add_executable(lbm3d_full_fine_reference_contract EXCLUDE_FROM_ALL
    Tests/Core/full_fine_reference_contract.cpp)
target_link_libraries(lbm3d_full_fine_reference_contract PRIVATE
    lbm3d_caseio lbm3d_solver)
target_include_directories(lbm3d_full_fine_reference_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Core)
lbm3d_setup_target(lbm3d_full_fine_reference_contract)

add_executable(lbm3d_interface_stress EXCLUDE_FROM_ALL
    Tests/Core/interface_stress.cpp)
target_link_libraries(lbm3d_interface_stress PRIVATE lbm3d_hierarchy)
target_include_directories(lbm3d_interface_stress PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Refinement)
lbm3d_setup_target(lbm3d_interface_stress)

add_executable(lbm3d_interface_diagnostics EXCLUDE_FROM_ALL
    Tests/Core/interface_diagnostics.cpp)
target_link_libraries(lbm3d_interface_diagnostics PRIVATE lbm3d_hierarchy)
target_include_directories(lbm3d_interface_diagnostics PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Benchmarks/TGV3D)
lbm3d_setup_target(lbm3d_interface_diagnostics)

add_executable(lbm3d_refinement_hierarchy_contract EXCLUDE_FROM_ALL
    Tests/Core/refinement_hierarchy_contract.cpp)
target_link_libraries(lbm3d_refinement_hierarchy_contract PRIVATE
    lbm3d_caseio lbm3d_hierarchy)
target_include_directories(lbm3d_refinement_hierarchy_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Core)
lbm3d_setup_target(lbm3d_refinement_hierarchy_contract)

add_executable(lbm3d_refinement_sparse_gap_contract EXCLUDE_FROM_ALL
    Tests/Core/refinement_sparse_gap_contract.cpp)
target_link_libraries(lbm3d_refinement_sparse_gap_contract PRIVATE
    lbm3d_caseio lbm3d_hierarchy)
target_include_directories(lbm3d_refinement_sparse_gap_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Core
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Refinement)
lbm3d_setup_target(lbm3d_refinement_sparse_gap_contract)

add_executable(lbm3d_refinement_macro_compare EXCLUDE_FROM_ALL
    Benchmarks/Refinement/refinement_macro_compare.cpp)
target_compile_features(lbm3d_refinement_macro_compare PRIVATE cxx_std_17)

add_executable(lbm3d_volumetric_transfer_contract EXCLUDE_FROM_ALL
    Tests/Core/volumetric_transfer_contract.cpp)
target_link_libraries(lbm3d_volumetric_transfer_contract PRIVATE AMReX::amrex_3d)
target_include_directories(lbm3d_volumetric_transfer_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Case
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Model
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Refinement)
lbm3d_setup_target(lbm3d_volumetric_transfer_contract)

add_executable(lbm3d_reflected_transport_distributed_contract EXCLUDE_FROM_ALL
    Tests/IBM/reflected_transport_distributed.cpp)
target_link_libraries(lbm3d_reflected_transport_distributed_contract PRIVATE
    lbm3d_caseio)
target_compile_options(lbm3d_reflected_transport_distributed_contract PRIVATE
    -UNDEBUG)
lbm3d_setup_target(lbm3d_reflected_transport_distributed_contract)

add_executable(lbm3d_reflected_population_gather_contract EXCLUDE_FROM_ALL
    Tests/IBM/reflected_population_gather.cpp)
target_include_directories(lbm3d_reflected_population_gather_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Core)
target_link_libraries(lbm3d_reflected_population_gather_contract PRIVATE
    lbm3d_ibm)
target_compile_options(lbm3d_reflected_population_gather_contract PRIVATE
    -UNDEBUG)
lbm3d_setup_target(lbm3d_reflected_population_gather_contract)

add_executable(lbm3d_reflected_target_routes_contract EXCLUDE_FROM_ALL
    Tests/IBM/reflected_target_routes.cpp)
target_include_directories(lbm3d_reflected_target_routes_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Core)
target_link_libraries(lbm3d_reflected_target_routes_contract PRIVATE
    lbm3d_ibm)
target_compile_options(lbm3d_reflected_target_routes_contract PRIVATE
    -UNDEBUG)
lbm3d_setup_target(lbm3d_reflected_target_routes_contract)

add_executable(lbm3d_reflected_population_gpu_contract EXCLUDE_FROM_ALL
    Tests/IBM/reflected_population_gpu.cpp
    Tests/IBM/ReflectedPopulationReference.cpp)
target_include_directories(lbm3d_reflected_population_gpu_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Core
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess)
target_link_libraries(lbm3d_reflected_population_gpu_contract PRIVATE
    lbm3d_ibm)
target_compile_options(lbm3d_reflected_population_gpu_contract PRIVATE
    -UNDEBUG)
lbm3d_setup_target(lbm3d_reflected_population_gpu_contract)

add_executable(lbm3d_refined_surfel_contract EXCLUDE_FROM_ALL
    Tests/IBM/refined_surfel_contract.cpp
    Source/Application/PackageInitialState.cpp)
target_link_libraries(lbm3d_refined_surfel_contract PRIVATE
    lbm3d_ibm lbm3d_caseio lbm3d_hierarchy)
target_include_directories(lbm3d_refined_surfel_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Application
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Sampling
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Output)
target_compile_definitions(lbm3d_refined_surfel_contract PRIVATE
    LBM_ENABLE_TEST_HOOKS=$<BOOL:${LBM_ENABLE_TEST_HOOKS}>)
target_compile_options(lbm3d_refined_surfel_contract PRIVATE -UNDEBUG)
lbm3d_setup_target(lbm3d_refined_surfel_contract)

if (LBM_ENABLE_TEST_HOOKS)
    add_executable(lbm3d_wall_channel_contract EXCLUDE_FROM_ALL
        Tests/IBM/wall_channel_contract.cpp)
    target_link_libraries(lbm3d_wall_channel_contract PRIVATE
        lbm3d_ibm lbm3d_caseio lbm3d_solver)
    target_compile_definitions(lbm3d_wall_channel_contract PRIVATE LBM_ENABLE_TEST_HOOKS=1)
    target_compile_options(lbm3d_wall_channel_contract PRIVATE -UNDEBUG)
    lbm3d_setup_target(lbm3d_wall_channel_contract)
endif()
