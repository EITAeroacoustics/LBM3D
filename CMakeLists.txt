cmake_minimum_required(VERSION 3.25)

project(LBM3D VERSION 0.1.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
find_package(Threads REQUIRED)

option(LBM_DISTRIBUTION_FP32 "Store D3Q19 rest-equilibrium deviations in FP32" ON)
option(LBM_BUILD_PREPROCESS "Build the preprocessing program" ON)
option(LBM_ENABLE_TEST_HOOKS "Enable benchmark timing and FIFO field stream" OFF)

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
    Source/Solver/CompositeMetrics.cpp
    Source/LBM3D/LBM3D.cpp
    Source/LBM3D/InitializeState.cpp
    Source/LBM3D/AdvanceAA.cpp
    Source/LBM3D/OpenBoundary.cpp
    Source/LBM3D/WallBoundary.cpp
    Source/LBM3D/HaloExchange.cpp
    Source/Refinement/CoarseFineBoundary.cpp)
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
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/Source/Case>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/lbm3d>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/Source/Internal
        ${CMAKE_CURRENT_SOURCE_DIR}/Source/Refinement)
setup_target_for_cuda_compilation(lbm3d_solver)

add_library(lbm3d_caseio STATIC
    Source/CaseIO/CasePackage.cpp
    Source/CaseIO/SurfelPackage.cpp
    Source/CaseIO/ReflectedTransportPackage.cpp)
add_library(LBM3D::caseio ALIAS lbm3d_caseio)
set_target_properties(lbm3d_caseio PROPERTIES EXPORT_NAME caseio)
target_include_directories(lbm3d_caseio PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/Source/CaseIO>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/Source/Case>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/lbm3d>)
target_include_directories(lbm3d_caseio PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/LBM3D)
target_link_libraries(lbm3d_caseio PUBLIC AMReX::amrex_3d Threads::Threads)
setup_target_for_cuda_compilation(lbm3d_caseio)

add_library(lbm3d_ibm STATIC
    Source/IBM/CompositeFluidVolumeCorrection.cpp
    Source/IBM/PostCollisionCellSampler.cpp
    Source/IBM/ReflectedPopulationGather.cpp
    Source/IBM/ReflectedPopulationGpu.cpp
    Source/IBM/ReflectedTargetRoutes.cpp
    Source/IBM/ReflectedTargetRows.cpp
    Source/IBM/ReflectedTargetWriter.cpp
    Source/IBM/ReflectedTransportCorrection.cpp
    Source/IBM/SurfelBounce.cpp
    Source/IBM/SurfelBounceRoutes.cpp
    Source/IBM/SurfelCorrection.cpp
    Source/IBM/SurfelDirectPlan.cpp
    Source/IBM/SurfelRoutes.cpp
    Source/IBM/SurfelGather.cpp
    Source/IBM/SurfelGpuBounce.cpp
    Source/IBM/SurfelGpuSampler.cpp
    Source/IBM/SurfelGpuSlotWriter.cpp
    Source/IBM/SurfelSlotRoutes.cpp
    Source/IBM/SurfelSlotValues.cpp
    Source/IBM/SurfelSweptExchange.cpp
    Source/IBM/SurfelVolumeExchange.cpp)
target_link_libraries(lbm3d_ibm PUBLIC lbm3d_caseio lbm3d_solver)
target_include_directories(lbm3d_ibm PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/IBM)
setup_target_for_cuda_compilation(lbm3d_ibm)

add_executable(lbm3d
    Source/Solver/run.cpp
    Source/Solver/RunRefinedPackage.cpp
    Source/Solver/RunDiagnostics.cpp
    Source/Solver/SolverInput.cpp
    Source/Solver/SamplePlane.cpp
    Source/Solver/SamplePoints.cpp
    Source/Solver/StateMetrics.cpp
    Source/Solver/StateSummary.cpp)
target_link_libraries(lbm3d PRIVATE lbm3d_caseio lbm3d_solver lbm3d_ibm)
target_compile_definitions(lbm3d PRIVATE
    LBM_ENABLE_TEST_HOOKS=$<BOOL:${LBM_ENABLE_TEST_HOOKS}>)
if (LBM_ENABLE_TEST_HOOKS)
    target_sources(lbm3d PRIVATE Source/Solver/StateStream.cpp)
endif ()
setup_target_for_cuda_compilation(lbm3d)
install(TARGETS lbm3d RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

install(TARGETS lbm3d_solver lbm3d_caseio EXPORT LBM3DTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES
    Source/Solver/Driver.H
    Source/Solver/CompositeMetrics.H
    Source/Solver/SolverParameters.H
    Source/Case/CaseData.H
    Source/LBM3D/BodyForce.H
    Source/LBM3D/Collision.H
    Source/LBM3D/D3Q19.H
    Source/LBM3D/Distribution.H
    Source/LBM3D/Equilibrium.H
    Source/LBM3D/GridLayout.H
    Source/LBM3D/InitialStateWriter.H
    Source/LBM3D/LBM3D.H
    Source/LBM3D/Moments.H
    Source/LBM3D/PhysicalPopulations.H
    Source/LBM3D/PopulationStepCorrection.H
    Source/LBM3D/CaseDefinition.H
    Source/CaseIO/CasePackage.H
    Source/CaseIO/SurfelPackage.H
    Source/CaseIO/ReflectedTransportPackage.H
    Source/Preprocess/InitialMacroWriter.H
    Source/Preprocess/PreprocessCase.H
    Source/Preprocess/SurfelTypes.H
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
    Tests/Core/lifecycle_contract.cpp
    Source/Solver/SolverInput.cpp)
target_link_libraries(lbm3d_lifecycle_contract PRIVATE lbm3d_solver)
setup_target_for_cuda_compilation(lbm3d_lifecycle_contract)

add_executable(lbm3d_step_correction_contract EXCLUDE_FROM_ALL
    Tests/Core/step_correction_contract.cpp)
target_link_libraries(lbm3d_step_correction_contract PRIVATE lbm3d_solver)
target_include_directories(lbm3d_step_correction_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Core)
setup_target_for_cuda_compilation(lbm3d_step_correction_contract)

add_executable(lbm3d_wall_boundary_contract EXCLUDE_FROM_ALL
    Tests/Core/wall_boundary_contract.cpp
    Source/Solver/SolverInput.cpp
    Source/Solver/StateStream.cpp)
target_link_libraries(lbm3d_wall_boundary_contract PRIVATE lbm3d_solver)
setup_target_for_cuda_compilation(lbm3d_wall_boundary_contract)

add_executable(lbm3d_final_state_contract EXCLUDE_FROM_ALL
    Tests/Core/final_state_contract.cpp
    Source/Solver/RunDiagnostics.cpp
    Source/Solver/StateMetrics.cpp
    Source/Solver/StateSummary.cpp
    Source/Solver/SamplePlane.cpp
    Source/Solver/SamplePoints.cpp)
target_link_libraries(lbm3d_final_state_contract PRIVATE lbm3d_solver)
target_compile_definitions(lbm3d_final_state_contract PRIVATE LBM_ENABLE_TEST_HOOKS=0)
setup_target_for_cuda_compilation(lbm3d_final_state_contract)

add_executable(lbm3d_refinement_package_contract EXCLUDE_FROM_ALL
    Tests/Core/refinement_package_contract.cpp)
target_link_libraries(lbm3d_refinement_package_contract PRIVATE lbm3d_caseio)
setup_target_for_cuda_compilation(lbm3d_refinement_package_contract)

add_executable(lbm3d_refinement_level_contract EXCLUDE_FROM_ALL
    Tests/Core/refinement_level_contract.cpp)
target_link_libraries(lbm3d_refinement_level_contract PRIVATE
    lbm3d_caseio lbm3d_solver)
target_include_directories(lbm3d_refinement_level_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Refinement)
setup_target_for_cuda_compilation(lbm3d_refinement_level_contract)

add_executable(lbm3d_full_fine_reference_contract EXCLUDE_FROM_ALL
    Tests/Core/full_fine_reference_contract.cpp)
target_link_libraries(lbm3d_full_fine_reference_contract PRIVATE
    lbm3d_caseio lbm3d_solver)
target_include_directories(lbm3d_full_fine_reference_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Core)
setup_target_for_cuda_compilation(lbm3d_full_fine_reference_contract)

add_executable(lbm3d_refinement_hierarchy_contract EXCLUDE_FROM_ALL
    Tests/Core/refinement_hierarchy_contract.cpp)
target_link_libraries(lbm3d_refinement_hierarchy_contract PRIVATE
    lbm3d_caseio lbm3d_solver)
target_include_directories(lbm3d_refinement_hierarchy_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Core)
setup_target_for_cuda_compilation(lbm3d_refinement_hierarchy_contract)

add_executable(lbm3d_refinement_sparse_gap_contract EXCLUDE_FROM_ALL
    Tests/Core/refinement_sparse_gap_contract.cpp)
target_link_libraries(lbm3d_refinement_sparse_gap_contract PRIVATE lbm3d_solver)
target_include_directories(lbm3d_refinement_sparse_gap_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Core
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Refinement)
setup_target_for_cuda_compilation(lbm3d_refinement_sparse_gap_contract)

add_executable(lbm3d_refinement_macro_compare EXCLUDE_FROM_ALL
    Benchmarks/Refinement/refinement_macro_compare.cpp)
target_compile_features(lbm3d_refinement_macro_compare PRIVATE cxx_std_17)

add_executable(lbm3d_volumetric_transfer_contract EXCLUDE_FROM_ALL
    Tests/Core/volumetric_transfer_contract.cpp)
target_link_libraries(lbm3d_volumetric_transfer_contract PRIVATE AMReX::amrex_3d)
target_include_directories(lbm3d_volumetric_transfer_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/LBM3D
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Refinement)
setup_target_for_cuda_compilation(lbm3d_volumetric_transfer_contract)

add_executable(lbm3d_surfel_geometry_contract EXCLUDE_FROM_ALL
    Tests/IBM/surfel_geometry.cpp
    Source/Preprocess/SurfelGeometry.cpp)
target_include_directories(lbm3d_surfel_geometry_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/LBM3D)
target_compile_options(lbm3d_surfel_geometry_contract PRIVATE -UNDEBUG)

add_executable(lbm3d_surfel_generation_contract EXCLUDE_FROM_ALL
    Tests/IBM/surfel_generation.cpp
    Source/Preprocess/SurfelGeneration.cpp
    Source/Preprocess/SurfelPlan.cpp
    Source/Preprocess/SurfelGeometry.cpp)
target_include_directories(lbm3d_surfel_generation_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/LBM3D)
target_compile_options(lbm3d_surfel_generation_contract PRIVATE -UNDEBUG)

add_executable(lbm3d_reflected_target_plan_contract EXCLUDE_FROM_ALL
    Tests/IBM/reflected_target_plan.cpp
    Tests/IBM/ReflectedTargetReference.cpp
    Source/Preprocess/SurfelGeneration.cpp
    Source/Preprocess/SurfelPlan.cpp
    Source/Preprocess/SurfelGeometry.cpp)
target_include_directories(lbm3d_reflected_target_plan_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/LBM3D)
target_compile_options(lbm3d_reflected_target_plan_contract PRIVATE -UNDEBUG)

add_executable(lbm3d_population_gradient_plan_contract EXCLUDE_FROM_ALL
    Tests/IBM/population_gradient_plan.cpp
    Source/Preprocess/PopulationGradientPlan.cpp
    Source/Preprocess/SurfelGeometry.cpp)
target_include_directories(lbm3d_population_gradient_plan_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess)
target_compile_options(lbm3d_population_gradient_plan_contract PRIVATE -UNDEBUG)

add_executable(lbm3d_reflected_population_transport_contract EXCLUDE_FROM_ALL
    Tests/IBM/reflected_population_transport.cpp
    Tests/IBM/ReflectedPopulationReference.cpp
    Source/Preprocess/PopulationGradientPlan.cpp
    Tests/IBM/ReflectedTargetReference.cpp
    Source/Preprocess/SurfelGeneration.cpp
    Source/Preprocess/SurfelPlan.cpp
    Source/Preprocess/SurfelGeometry.cpp)
target_include_directories(lbm3d_reflected_population_transport_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/LBM3D)
target_compile_options(lbm3d_reflected_population_transport_contract PRIVATE -UNDEBUG)

add_executable(lbm3d_reflected_transport_package_contract EXCLUDE_FROM_ALL
    Tests/IBM/reflected_transport_package.cpp
    Source/CaseIO/ReflectedTransportPackage.cpp)
target_include_directories(lbm3d_reflected_transport_package_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/CaseIO
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/LBM3D)
target_compile_options(lbm3d_reflected_transport_package_contract PRIVATE -UNDEBUG)

add_executable(lbm3d_reflected_transport_fragments_contract EXCLUDE_FROM_ALL
    Tests/IBM/reflected_transport_fragments.cpp
    Source/Preprocess/ReflectedTransportFragments.cpp
    Source/Preprocess/GpuReflectedMoments.cpp
    Source/Preprocess/SurfelGeometry.cpp
    Source/Preprocess/SurfelGeneration.cpp
    Source/Preprocess/SurfelPlan.cpp
    Source/CaseIO/ReflectedTransportPackage.cpp)
target_include_directories(lbm3d_reflected_transport_fragments_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/CaseIO
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/LBM3D)
target_compile_options(lbm3d_reflected_transport_fragments_contract PRIVATE
    -UNDEBUG)
target_link_libraries(lbm3d_reflected_transport_fragments_contract PRIVATE
    AMReX::amrex_3d)
setup_target_for_cuda_compilation(lbm3d_reflected_transport_fragments_contract)

add_executable(lbm3d_reflected_transport_distributed_contract EXCLUDE_FROM_ALL
    Tests/IBM/reflected_transport_distributed.cpp)
target_link_libraries(lbm3d_reflected_transport_distributed_contract PRIVATE
    lbm3d_caseio)
target_compile_options(lbm3d_reflected_transport_distributed_contract PRIVATE
    -UNDEBUG)
setup_target_for_cuda_compilation(lbm3d_reflected_transport_distributed_contract)

add_executable(lbm3d_post_collision_cell_sampler_contract EXCLUDE_FROM_ALL
    Tests/IBM/post_collision_cell_sampler.cpp)
target_include_directories(lbm3d_post_collision_cell_sampler_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Core)
target_link_libraries(lbm3d_post_collision_cell_sampler_contract PRIVATE
    lbm3d_ibm)
target_compile_options(lbm3d_post_collision_cell_sampler_contract PRIVATE
    -UNDEBUG)
setup_target_for_cuda_compilation(lbm3d_post_collision_cell_sampler_contract)

add_executable(lbm3d_reflected_population_gather_contract EXCLUDE_FROM_ALL
    Tests/IBM/reflected_population_gather.cpp)
target_include_directories(lbm3d_reflected_population_gather_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Core)
target_link_libraries(lbm3d_reflected_population_gather_contract PRIVATE
    lbm3d_ibm)
target_compile_options(lbm3d_reflected_population_gather_contract PRIVATE
    -UNDEBUG)
setup_target_for_cuda_compilation(lbm3d_reflected_population_gather_contract)

add_executable(lbm3d_reflected_target_routes_contract EXCLUDE_FROM_ALL
    Tests/IBM/reflected_target_routes.cpp)
target_include_directories(lbm3d_reflected_target_routes_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Core)
target_link_libraries(lbm3d_reflected_target_routes_contract PRIVATE
    lbm3d_ibm)
target_compile_options(lbm3d_reflected_target_routes_contract PRIVATE
    -UNDEBUG)
setup_target_for_cuda_compilation(lbm3d_reflected_target_routes_contract)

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
setup_target_for_cuda_compilation(lbm3d_reflected_population_gpu_contract)

add_executable(lbm3d_surfel_fluid_cells_contract EXCLUDE_FROM_ALL
    Tests/IBM/surfel_fluid_cells.cpp
    Source/Preprocess/SurfelFluidCells.cpp
    Source/Preprocess/SurfelGeometry.cpp)
target_include_directories(lbm3d_surfel_fluid_cells_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess)
target_compile_options(lbm3d_surfel_fluid_cells_contract PRIVATE -UNDEBUG)

add_executable(lbm3d_surfel_closed_volume_contract EXCLUDE_FROM_ALL
    Tests/IBM/surfel_closed_volume.cpp
    Source/Preprocess/SurfelGeometry.cpp)
target_include_directories(lbm3d_surfel_closed_volume_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess)
target_compile_options(lbm3d_surfel_closed_volume_contract PRIVATE -UNDEBUG)

add_executable(lbm3d_surfel_package_contract EXCLUDE_FROM_ALL
    Tests/IBM/surfel_package_contract.cpp)
target_link_libraries(lbm3d_surfel_package_contract PRIVATE lbm3d_ibm)
target_compile_options(lbm3d_surfel_package_contract PRIVATE -UNDEBUG)
setup_target_for_cuda_compilation(lbm3d_surfel_package_contract)

add_executable(lbm3d_refined_surfel_contract EXCLUDE_FROM_ALL
    Tests/IBM/refined_surfel_contract.cpp)
target_link_libraries(lbm3d_refined_surfel_contract PRIVATE lbm3d_ibm)
target_compile_options(lbm3d_refined_surfel_contract PRIVATE -UNDEBUG)
setup_target_for_cuda_compilation(lbm3d_refined_surfel_contract)

add_executable(lbm3d_solid_isolation_contract EXCLUDE_FROM_ALL
    Tests/IBM/refined_solid_isolation.cpp)
target_link_libraries(lbm3d_solid_isolation_contract PRIVATE lbm3d_ibm)
target_compile_options(lbm3d_solid_isolation_contract PRIVATE -UNDEBUG)
setup_target_for_cuda_compilation(lbm3d_solid_isolation_contract)

if (LBM_BUILD_PREPROCESS)
    option(LBM_BUILD_BENCHMARK_CASES "Include TGV and square-duct preprocessing cases" ON)
    add_executable(lbm3d_distributed_records_contract EXCLUDE_FROM_ALL
        Tests/Preprocess/distributed_records.cpp
        Source/Preprocess/DistributedRecords.cpp)
    target_include_directories(lbm3d_distributed_records_contract PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess)
    target_link_libraries(lbm3d_distributed_records_contract PRIVATE
        AMReX::amrex_3d)
    setup_target_for_cuda_compilation(lbm3d_distributed_records_contract)
    add_executable(lbm3d_preprocess
        Source/Preprocess/preprocess.cpp
        Source/Preprocess/UniformCase.cpp
        Source/Preprocess/SurfelGeometry.cpp
        Source/Preprocess/SurfelGeneration.cpp
        Source/Preprocess/SurfelPlan.cpp
        Source/Preprocess/SurfelFluidCells.cpp
        Source/Preprocess/SurfelPackageWriter.cpp
        Source/Preprocess/PopulationGradientPlan.cpp
        Source/Preprocess/ReflectedTransportFragments.cpp
        Source/Preprocess/GpuReflectedMoments.cpp
        Source/Preprocess/ReflectedTransportWriter.cpp
        Source/Preprocess/ReflectedTransportAudit.cpp
        Source/Preprocess/DistributedRecords.cpp)
    target_include_directories(lbm3d_preprocess PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess
        ${CMAKE_CURRENT_SOURCE_DIR}/Source/LBM3D)
    target_link_libraries(lbm3d_preprocess PRIVATE lbm3d_caseio Threads::Threads)
    target_compile_definitions(lbm3d_preprocess PRIVATE
        LBM_HAS_BENCHMARK_CASES=$<BOOL:${LBM_BUILD_BENCHMARK_CASES}>)
    if (LBM_BUILD_BENCHMARK_CASES)
        add_library(lbm3d_tgv3d_case STATIC
            Benchmarks/TGV3D/PreprocessCase.cpp)
        target_include_directories(lbm3d_tgv3d_case PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}/Benchmarks/TGV3D
            ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess
            ${CMAKE_CURRENT_SOURCE_DIR}/Source/Case)
        target_link_libraries(lbm3d_tgv3d_case PUBLIC AMReX::amrex_3d)
        setup_target_for_cuda_compilation(lbm3d_tgv3d_case)

        add_library(lbm3d_square_duct_case STATIC
            Benchmarks/SquareDuct/PreprocessCase.cpp)
        target_include_directories(lbm3d_square_duct_case PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}/Benchmarks/SquareDuct
            ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess
            ${CMAKE_CURRENT_SOURCE_DIR}/Source/Case)
        target_link_libraries(lbm3d_square_duct_case PUBLIC AMReX::amrex_3d)
        setup_target_for_cuda_compilation(lbm3d_square_duct_case)

        add_library(lbm3d_sphere3d_case STATIC
            Benchmarks/Sphere3D/PreprocessCase.cpp)
        target_include_directories(lbm3d_sphere3d_case PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}/Benchmarks/Sphere3D
            ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess
            ${CMAKE_CURRENT_SOURCE_DIR}/Source/Case)
        target_link_libraries(lbm3d_sphere3d_case PUBLIC AMReX::amrex_3d)
        setup_target_for_cuda_compilation(lbm3d_sphere3d_case)
        target_link_libraries(lbm3d_preprocess PRIVATE
            lbm3d_tgv3d_case lbm3d_square_duct_case lbm3d_sphere3d_case)
    endif ()
    setup_target_for_cuda_compilation(lbm3d_preprocess)
    set(preprocess_cuda_release_options
        $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CUDA>>:-O3>
        $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CUDA>>:-DNDEBUG>
        $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CUDA>>:-Xcompiler=-O3>)
    target_compile_options(lbm3d_caseio PRIVATE
        ${preprocess_cuda_release_options})
    target_compile_options(lbm3d_preprocess PRIVATE
        ${preprocess_cuda_release_options})
    install(TARGETS lbm3d_preprocess
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif ()
