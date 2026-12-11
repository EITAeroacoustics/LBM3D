option(LBM_BUILD_BENCHMARK_CASES "Include TGV, square-duct and sphere preprocessing cases" ON)
add_executable(lbm3d_distributed_records_contract EXCLUDE_FROM_ALL
    Tests/Preprocess/distributed_records.cpp
    Source/Preprocess/DistributedRecords.cpp)
target_include_directories(lbm3d_distributed_records_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess)
target_link_libraries(lbm3d_distributed_records_contract PRIVATE
    AMReX::amrex_3d)
add_executable(lbm3d_preprocess
    Source/Preprocess/preprocess.cpp
    Source/Preprocess/PreprocessGrid.cpp
    Source/Preprocess/UniformCase.cpp
    Source/Preprocess/StlSurface.cpp
    Source/Preprocess/SurfelGeometry.cpp
    Source/Preprocess/SurfelGeneration.cpp
    Source/Preprocess/SurfaceTriangleIndex.cpp
    Source/Preprocess/SurfaceRouting.cpp
    Source/Preprocess/SurfacePreparation.cpp
    Source/Preprocess/DistributedSurfaceValidation.cpp
    Source/Preprocess/DistributedSurfaceIntersection.cpp
    Source/Preprocess/SurfaceIntersection.cpp
    Source/Preprocess/SurfelPlan.cpp
    Source/Preprocess/SurfelFluidCells.cpp
    Source/Preprocess/SurfelPackageWriter.cpp
    Source/Preprocess/PopulationGradientPlan.cpp
    Source/Preprocess/ReflectedTransportFragments.cpp
    Source/Preprocess/ReflectedMoments.cpp
    Source/Preprocess/ReflectedTransportWriter.cpp
    Source/Preprocess/ReflectedTransportAudit.cpp
    Source/Preprocess/DistributedRecords.cpp)
target_include_directories(lbm3d_preprocess PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess)
target_link_libraries(lbm3d_preprocess PRIVATE lbm3d_caseio_writer)
target_compile_definitions(lbm3d_preprocess PRIVATE
    LBM_HAS_BENCHMARK_CASES=$<BOOL:${LBM_BUILD_BENCHMARK_CASES}>)
if (LBM_BUILD_BENCHMARK_CASES)
    add_library(lbm3d_tgv3d_case STATIC
        Benchmarks/TGV3D/PreprocessCase.cpp)
    target_include_directories(lbm3d_tgv3d_case PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/Benchmarks/TGV3D
        ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess)
    target_link_libraries(lbm3d_tgv3d_case PUBLIC lbm3d_caseio)

    add_library(lbm3d_square_duct_case STATIC
        Benchmarks/SquareDuct/PreprocessCase.cpp)
    target_include_directories(lbm3d_square_duct_case PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/Benchmarks/SquareDuct
        ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess)
    target_link_libraries(lbm3d_square_duct_case PUBLIC lbm3d_caseio)

    add_library(lbm3d_sphere3d_case STATIC
        Benchmarks/Sphere3D/PreprocessCase.cpp)
    target_include_directories(lbm3d_sphere3d_case PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/Benchmarks/Sphere3D
        ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess)
    target_link_libraries(lbm3d_sphere3d_case PUBLIC lbm3d_caseio)
    target_link_libraries(lbm3d_preprocess PRIVATE
        lbm3d_tgv3d_case lbm3d_square_duct_case lbm3d_sphere3d_case)
endif ()
target_link_libraries(lbm3d_preprocess PRIVATE OpenMP::OpenMP_CXX)
install(TARGETS lbm3d_preprocess
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

add_executable(lbm3d_reflected_transport_fragments_contract EXCLUDE_FROM_ALL
    Tests/IBM/reflected_transport_fragments.cpp
    Source/Preprocess/ReflectedTransportFragments.cpp
    Source/Preprocess/ReflectedMoments.cpp
    Source/Preprocess/SurfelGeometry.cpp
    Source/Preprocess/SurfelGeneration.cpp
    Source/Preprocess/SurfelPlan.cpp)
target_include_directories(lbm3d_reflected_transport_fragments_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/CaseIO
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Case
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Model)
target_compile_options(lbm3d_reflected_transport_fragments_contract PRIVATE
    -UNDEBUG)
target_link_libraries(lbm3d_reflected_transport_fragments_contract PRIVATE
    lbm3d_caseio_writer OpenMP::OpenMP_CXX)

add_executable(lbm3d_surfel_geometry_contract EXCLUDE_FROM_ALL
    Tests/IBM/surfel_geometry.cpp
    Source/Preprocess/SurfelGeometry.cpp)
target_include_directories(lbm3d_surfel_geometry_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Case
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Model)
target_compile_options(lbm3d_surfel_geometry_contract PRIVATE -UNDEBUG)

add_executable(lbm3d_surfel_generation_contract EXCLUDE_FROM_ALL
    Tests/IBM/surfel_generation.cpp
    Source/Preprocess/SurfelGeneration.cpp
    Source/Preprocess/SurfelPlan.cpp
    Source/Preprocess/SurfelGeometry.cpp)
target_include_directories(lbm3d_surfel_generation_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Case
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Model)
target_compile_options(lbm3d_surfel_generation_contract PRIVATE -UNDEBUG)

add_executable(lbm3d_reflected_target_plan_contract EXCLUDE_FROM_ALL
    Tests/IBM/reflected_target_plan.cpp
    Tests/IBM/ReflectedTargetReference.cpp
    Source/Preprocess/SurfelGeneration.cpp
    Source/Preprocess/SurfelPlan.cpp
    Source/Preprocess/SurfelGeometry.cpp)
target_include_directories(lbm3d_reflected_target_plan_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Case
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Model)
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
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Case
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Model)
target_compile_options(lbm3d_reflected_population_transport_contract PRIVATE -UNDEBUG)

add_executable(lbm3d_reflected_transport_package_contract EXCLUDE_FROM_ALL
    Tests/IBM/reflected_transport_package.cpp)
target_include_directories(lbm3d_reflected_transport_package_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/CaseIO
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Case
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Model)
target_compile_options(lbm3d_reflected_transport_package_contract PRIVATE -UNDEBUG)
target_link_libraries(lbm3d_reflected_transport_package_contract PRIVATE
    lbm3d_caseio_writer)

add_executable(lbm3d_surfel_fluid_cells_contract EXCLUDE_FROM_ALL
    Tests/IBM/surfel_fluid_cells.cpp
    Source/Preprocess/SurfelFluidCells.cpp
    Source/Preprocess/SurfelGeometry.cpp)
target_include_directories(lbm3d_surfel_fluid_cells_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess)
target_compile_options(lbm3d_surfel_fluid_cells_contract PRIVATE -UNDEBUG)

add_executable(lbm3d_surfel_closed_volume_contract EXCLUDE_FROM_ALL
    Tests/IBM/surfel_closed_volume.cpp
    Source/Preprocess/NonconvexVoxelMoment.cpp
    Source/Preprocess/SurfelGeometry.cpp)
target_include_directories(lbm3d_surfel_closed_volume_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess
    ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Geometry)
target_compile_options(lbm3d_surfel_closed_volume_contract PRIVATE -UNDEBUG)

add_executable(lbm3d_nonconvex_voxel_partition_contract EXCLUDE_FROM_ALL
    Tests/IBM/nonconvex_voxel_partition.cpp
    Source/Preprocess/NonconvexVoxelPartition.cpp
    Source/Preprocess/SurfelGeometry.cpp)
target_include_directories(lbm3d_nonconvex_voxel_partition_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess
    ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Geometry)
target_compile_options(lbm3d_nonconvex_voxel_partition_contract PRIVATE -UNDEBUG)

add_executable(lbm3d_nonconvex_first_hit_contract EXCLUDE_FROM_ALL
    Tests/IBM/nonconvex_first_hit.cpp
    Source/Preprocess/SurfaceRaycast.cpp)
target_include_directories(lbm3d_nonconvex_first_hit_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess
    ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Geometry)
target_compile_options(lbm3d_nonconvex_first_hit_contract PRIVATE -UNDEBUG)

add_executable(lbm3d_nonconvex_first_hit_support_contract EXCLUDE_FROM_ALL
    Tests/IBM/nonconvex_first_hit_support.cpp
    Source/Preprocess/FirstHitSupport.cpp
    Source/Preprocess/NonconvexVoxelPartition.cpp
    Source/Preprocess/SurfelGeneration.cpp
    Source/Preprocess/SurfelGeometry.cpp)
target_include_directories(lbm3d_nonconvex_first_hit_support_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess
    ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Geometry)
target_compile_options(lbm3d_nonconvex_first_hit_support_contract PRIVATE
    -UNDEBUG)

add_executable(lbm3d_stl_shard_contract EXCLUDE_FROM_ALL
    Tests/Preprocess/stl_shard.cpp
    Source/Preprocess/StlSurface.cpp)
target_include_directories(lbm3d_stl_shard_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess)
target_link_libraries(lbm3d_stl_shard_contract PRIVATE AMReX::amrex_3d)
target_compile_options(lbm3d_stl_shard_contract PRIVATE -UNDEBUG)

add_executable(lbm3d_surface_triangle_index_contract EXCLUDE_FROM_ALL
    Tests/Preprocess/surface_triangle_index.cpp
    Source/Preprocess/SurfaceTriangleIndex.cpp
    Source/Preprocess/SurfelGeneration.cpp
    Source/Preprocess/SurfelGeometry.cpp)
target_include_directories(lbm3d_surface_triangle_index_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess)
target_compile_options(lbm3d_surface_triangle_index_contract PRIVATE -UNDEBUG)

add_executable(lbm3d_surface_intersection_contract EXCLUDE_FROM_ALL
    Tests/Preprocess/surface_intersection.cpp
    Source/Preprocess/SurfaceIntersection.cpp)
target_include_directories(lbm3d_surface_intersection_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess)
target_compile_options(lbm3d_surface_intersection_contract PRIVATE -UNDEBUG)

add_executable(lbm3d_surface_routing_contract EXCLUDE_FROM_ALL
    Tests/Preprocess/surface_routing.cpp
    Source/Preprocess/SurfaceRouting.cpp
    Source/Preprocess/DistributedSurfaceValidation.cpp
    Source/Preprocess/DistributedSurfaceIntersection.cpp
    Source/Preprocess/SurfaceIntersection.cpp
    Source/Preprocess/SurfaceTriangleIndex.cpp
    Source/Preprocess/SurfelGeometry.cpp
    Source/Preprocess/SurfelFluidCells.cpp
    Source/Preprocess/DistributedRecords.cpp)
target_include_directories(lbm3d_surface_routing_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess)
target_link_libraries(lbm3d_surface_routing_contract PRIVATE AMReX::amrex_3d)
target_compile_options(lbm3d_surface_routing_contract PRIVATE -UNDEBUG)

add_executable(lbm3d_distributed_surface_validation_contract EXCLUDE_FROM_ALL
    Tests/Preprocess/distributed_surface_validation.cpp
    Source/Preprocess/StlSurface.cpp
    Source/Preprocess/DistributedSurfaceValidation.cpp
    Source/Preprocess/DistributedSurfaceIntersection.cpp
    Source/Preprocess/SurfaceIntersection.cpp
    Source/Preprocess/DistributedRecords.cpp)
target_include_directories(lbm3d_distributed_surface_validation_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess)
target_link_libraries(lbm3d_distributed_surface_validation_contract PRIVATE
    AMReX::amrex_3d)
target_compile_options(lbm3d_distributed_surface_validation_contract PRIVATE
    -UNDEBUG)

add_executable(lbm3d_distributed_point_location_contract EXCLUDE_FROM_ALL
    Tests/Preprocess/distributed_point_location.cpp
    Source/Preprocess/DistributedPointLocation.cpp
    Source/Preprocess/NonconvexVoxelMoment.cpp
    Source/Preprocess/NonconvexVoxelPartition.cpp
    Source/Preprocess/SurfelGeometry.cpp
    Source/Preprocess/StlSurface.cpp
    Source/Preprocess/DistributedRecords.cpp)
target_include_directories(lbm3d_distributed_point_location_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess
    ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Geometry)
target_link_libraries(lbm3d_distributed_point_location_contract PRIVATE
    AMReX::amrex_3d)
target_compile_options(lbm3d_distributed_point_location_contract PRIVATE
    -UNDEBUG)

add_executable(lbm3d_nonconvex_routed_voxels_contract EXCLUDE_FROM_ALL
    Tests/Preprocess/nonconvex_routed_voxels.cpp
    Source/Preprocess/NonconvexFluidBoxes.cpp
    Source/Preprocess/NonconvexTransportFragments.cpp
    Source/Preprocess/StlSurface.cpp
    Source/Preprocess/DistributedSurfaceValidation.cpp
    Source/Preprocess/DistributedSurfaceIntersection.cpp
    Source/Preprocess/SurfaceIntersection.cpp
    Source/Preprocess/SurfaceRouting.cpp
    Source/Preprocess/SurfaceTriangleIndex.cpp
    Source/Preprocess/DistributedPointLocation.cpp
    Source/Preprocess/NonconvexVoxelPartition.cpp
    Source/Preprocess/FirstHitSupport.cpp
    Source/Preprocess/SurfelGeneration.cpp
    Source/Preprocess/SurfelGeometry.cpp
    Source/Preprocess/DistributedRecords.cpp)
target_include_directories(lbm3d_nonconvex_routed_voxels_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Case
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/CaseIO
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Model)
target_link_libraries(lbm3d_nonconvex_routed_voxels_contract PRIVATE
    lbm3d_caseio_writer OpenMP::OpenMP_CXX)
target_compile_options(lbm3d_nonconvex_routed_voxels_contract PRIVATE
    -UNDEBUG)

foreach (contract IN ITEMS
    lbm3d_surfel_geometry_contract
    lbm3d_surfel_generation_contract
    lbm3d_reflected_target_plan_contract
    lbm3d_population_gradient_plan_contract
    lbm3d_reflected_population_transport_contract
    lbm3d_reflected_transport_package_contract
    lbm3d_surfel_fluid_cells_contract
    lbm3d_surface_triangle_index_contract
    lbm3d_surfel_closed_volume_contract
    lbm3d_nonconvex_voxel_partition_contract)
    target_link_libraries(${contract} PRIVATE AMReX::amrex_3d OpenMP::OpenMP_CXX)
endforeach ()
