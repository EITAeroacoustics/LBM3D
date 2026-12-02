cmake_minimum_required(VERSION 3.25)

project(LBM3D VERSION 0.1.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(LBM_DISTRIBUTION_FP32 "Store D3Q19 rest-equilibrium deviations in FP32" ON)
option(LBM_BUILD_TGV "Build the TGV example and its validation executables" ON)
option(LBM_BUILD_SQUARE_DUCT "Build the forced square-duct validation case" ON)

find_package(AMReX REQUIRED)
if (NOT TARGET AMReX::amrex_3d)
    message(FATAL_ERROR "LBM3D requires a 3D AMReX installation")
endif ()
if (NOT AMReX_MPI)
    message(FATAL_ERROR "LBM3D requires AMReX with MPI for multi-GPU runs")
endif ()
if (NOT AMReX_CUDA)
    message(FATAL_ERROR "LBM3D requires AMReX with CUDA")
endif ()
if (NOT AMReX_PRECISION STREQUAL "DOUBLE")
    message(FATAL_ERROR "LBM3D requires AMReX with DOUBLE precision")
endif ()
enable_language(CUDA)
include(AMReXTargetHelpers)

add_library(lbm3d_solver STATIC
    Source/Solver/Driver.cpp
    Source/LBM3D/LBM3D.cpp
    Source/LBM3D/InitializeState.cpp
    Source/LBM3D/AdvanceAA.cpp
    Source/LBM3D/WallBoundary.cpp
    Source/LBM3D/HaloExchange.cpp)
add_library(LBM3D::solver ALIAS lbm3d_solver)
set_target_properties(lbm3d_solver PROPERTIES EXPORT_NAME solver)
target_link_libraries(lbm3d_solver PUBLIC AMReX::amrex_3d)
if (LBM_DISTRIBUTION_FP32)
    target_compile_definitions(lbm3d_solver PUBLIC LBM_DISTRIBUTION_FP32=1)
else ()
    target_compile_definitions(lbm3d_solver PUBLIC LBM_DISTRIBUTION_FP32=0)
endif ()
target_include_directories(lbm3d_solver
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/Source/Solver>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/Source/LBM3D>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/lbm3d>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/Source/Internal)
setup_target_for_cuda_compilation(lbm3d_solver)

install(TARGETS lbm3d_solver EXPORT LBM3DTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES
    Source/Solver/Driver.H
    Source/LBM3D/BodyForce.H
    Source/LBM3D/BoundaryConditions.H
    Source/LBM3D/D3Q19.H
    Source/LBM3D/Distribution.H
    Source/LBM3D/Equilibrium.H
    Source/LBM3D/InitialStateWriter.H
    Source/LBM3D/LBM3D.H
    Source/LBM3D/Moments.H
    Source/LBM3D/PhysicalPopulations.H
    Source/LBM3D/CaseDefinition.H
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/lbm3d)
install(EXPORT LBM3DTargets
    FILE LBM3DTargets.cmake
    NAMESPACE LBM3D::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/LBM3D)
configure_package_config_file(
    cmake/LBM3DConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/LBM3DConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/LBM3D)
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/LBM3DConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMinorVersion)
install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/LBM3DConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/LBM3DConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/LBM3D)

add_executable(lbm3d_lifecycle_contract EXCLUDE_FROM_ALL
    Tests/Core/lifecycle_contract.cpp)
target_link_libraries(lbm3d_lifecycle_contract PRIVATE lbm3d_solver)
setup_target_for_cuda_compilation(lbm3d_lifecycle_contract)

add_executable(lbm3d_wall_boundary_contract EXCLUDE_FROM_ALL
    Tests/Core/wall_boundary_contract.cpp)
target_link_libraries(lbm3d_wall_boundary_contract PRIVATE lbm3d_solver)
setup_target_for_cuda_compilation(lbm3d_wall_boundary_contract)

if (LBM_BUILD_TGV)
    option(LBM_TIMING "Measure synchronized solver steps 11-60" OFF)
    add_library(lbm3d_tgv3d_case STATIC
        Benchmarks/TGV3D/CaseDefinition.cpp)
    target_include_directories(lbm3d_tgv3d_case PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/Benchmarks/TGV3D)
    target_link_libraries(lbm3d_tgv3d_case PUBLIC lbm3d_solver)
    setup_target_for_cuda_compilation(lbm3d_tgv3d_case)

    add_executable(lbm3d Benchmarks/TGV3D/main.cpp)
    target_link_libraries(lbm3d PRIVATE lbm3d_tgv3d_case)
    if (LBM_TIMING)
        target_compile_definitions(lbm3d PRIVATE LBM_TIMING=1)
    endif ()
    setup_target_for_cuda_compilation(lbm3d)

    add_executable(lbm3d_tgv3d_summary EXCLUDE_FROM_ALL
        Benchmarks/TGV3D/field_summary.cpp
        Benchmarks/TGV3D/FieldSummary.cpp
        Benchmarks/TGV3D/TgvDiagnostics.cpp)
    target_link_libraries(lbm3d_tgv3d_summary PRIVATE lbm3d_tgv3d_case)
    setup_target_for_cuda_compilation(lbm3d_tgv3d_summary)

    add_executable(lbm3d_tgv3d_bits EXCLUDE_FROM_ALL
        Benchmarks/TGV3D/field_bits.cpp)
    target_link_libraries(lbm3d_tgv3d_bits PRIVATE lbm3d_tgv3d_case)
    setup_target_for_cuda_compilation(lbm3d_tgv3d_bits)

    add_executable(lbm3d_tgv3d_mpi_bits EXCLUDE_FROM_ALL
        Benchmarks/TGV3D/field_bits_mpi.cpp)
    target_link_libraries(lbm3d_tgv3d_mpi_bits PRIVATE lbm3d_tgv3d_case)
    setup_target_for_cuda_compilation(lbm3d_tgv3d_mpi_bits)
endif ()

if (LBM_BUILD_SQUARE_DUCT)
    add_executable(lbm3d_square_duct
        Benchmarks/SquareDuct/main.cpp
        Benchmarks/SquareDuct/CaseDefinition.cpp)
    target_link_libraries(lbm3d_square_duct PRIVATE lbm3d_solver)
    setup_target_for_cuda_compilation(lbm3d_square_duct)
endif ()
