cmake_minimum_required(VERSION 3.25)

project(LBM3D LANGUAGES CXX)

option(LBM_TIMING "Measure synchronized TGV steps 101-600" OFF)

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
    Source/Solver/LBM3D.cpp
    Source/Solver/LBM3DInit.cpp
    Source/Solver/AdvanceAA.cpp
    Source/Solver/HaloExchange.cpp)
target_link_libraries(lbm3d_solver PUBLIC AMReX::amrex_3d)
target_include_directories(lbm3d_solver
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/Source/Solver
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/Source/LBM)
setup_target_for_cuda_compilation(lbm3d_solver)

add_executable(lbm3d
    Benchmarks/TGV3D/main.cpp
    Benchmarks/TGV3D/ProblemInit.cpp)
target_include_directories(lbm3d PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Benchmarks/TGV3D)
target_link_libraries(lbm3d PRIVATE lbm3d_solver)
if (LBM_TIMING)
    target_compile_definitions(lbm3d PRIVATE LBM_TIMING=1)
endif ()
setup_target_for_cuda_compilation(lbm3d)

add_executable(lbm3d_tgv3d_summary EXCLUDE_FROM_ALL
    Benchmarks/TGV3D/field_summary.cpp
    Benchmarks/TGV3D/ProblemInit.cpp)
target_include_directories(lbm3d_tgv3d_summary PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Benchmarks/TGV3D
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/LBM)
target_link_libraries(lbm3d_tgv3d_summary PRIVATE lbm3d_solver)
setup_target_for_cuda_compilation(lbm3d_tgv3d_summary)
