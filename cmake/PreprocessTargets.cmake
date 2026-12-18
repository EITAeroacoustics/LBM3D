option(LBM_BUILD_BENCHMARK_CASES "Include channel, TGV, square-duct and sphere preprocessing cases" ON)
if (AMReX_EB)
    add_executable(lbm3d_eb_transport_contract EXCLUDE_FROM_ALL
        Tests/Preprocess/eb_transport.cpp
        Source/Preprocess/EbTransport.cpp
        Source/Preprocess/DistributedRecords.cpp)
    target_include_directories(lbm3d_eb_transport_contract PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess
        ${CMAKE_CURRENT_SOURCE_DIR}/Source/Case
        ${CMAKE_CURRENT_SOURCE_DIR}/Source/Model)
    target_link_libraries(lbm3d_eb_transport_contract PRIVATE AMReX::amrex_3d)

    add_executable(lbm3d_wall_events EXCLUDE_FROM_ALL
        Tests/Preprocess/wall_events.cpp
        Tests/Preprocess/WallShearReplay.cpp
        Source/Preprocess/PopulationGradientPlan.cpp
        Source/Preprocess/EbTransport.cpp)
    target_compile_definitions(lbm3d_wall_events PRIVATE LBM_TRACE_WALL_EVENTS=1
        LBM_DISTRIBUTION_FP32=$<BOOL:${LBM_DISTRIBUTION_FP32}>)
    target_include_directories(lbm3d_wall_events PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/Source/LBM3D
        ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess
        ${CMAKE_CURRENT_SOURCE_DIR}/Source/Case
        ${CMAKE_CURRENT_SOURCE_DIR}/Source/Model)
    target_link_libraries(lbm3d_wall_events PRIVATE AMReX::amrex_3d)
endif ()
add_executable(lbm3d_distributed_records_contract EXCLUDE_FROM_ALL
    Tests/Preprocess/distributed_records.cpp
    Source/Preprocess/DistributedRecords.cpp)
target_include_directories(lbm3d_distributed_records_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess)
target_link_libraries(lbm3d_distributed_records_contract PRIVATE
    AMReX::amrex_3d)
add_library(exaflow_preprocess_objects OBJECT
    Source/Preprocess/preprocess.cpp
    Source/Preprocess/CaseRegistry.cpp
    Source/Preprocess/PreprocessInput.cpp
    Source/Preprocess/EbSurface.cpp
    Source/Preprocess/EbGeometry.cpp
    Source/Preprocess/EbAudit.cpp
    Source/Preprocess/EbTransport.cpp
    Source/Preprocess/PreprocessGrid.cpp
    Source/Preprocess/SolidCoarsening.cpp
    Source/Preprocess/TaggedGrid.cpp
    Source/Preprocess/UniformCase.cpp
    Source/Preprocess/StlSurface.cpp
    Source/Preprocess/DistributedSurfaceValidation.cpp
    Source/Preprocess/DistributedSurfaceIntersection.cpp
    Source/Preprocess/SurfaceIntersection.cpp
    Source/Preprocess/PopulationGradientPlan.cpp
    Source/Preprocess/DistributedRecords.cpp)
target_include_directories(exaflow_preprocess_objects PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess)
target_link_libraries(exaflow_preprocess_objects PUBLIC lbm3d_input lbm3d_caseio_writer)
target_compile_definitions(exaflow_preprocess_objects PRIVATE
    LBM_ENABLE_TEST_HOOKS=$<BOOL:${LBM_ENABLE_TEST_HOOKS}>
    LBM_HAS_BENCHMARK_CASES=$<BOOL:${LBM_BUILD_BENCHMARK_CASES}>)
if (LBM_BUILD_BENCHMARK_CASES)
    # One AMReX adapter shared by the offline research scripts.
    add_executable(lbm3d_layout Tools/amrex_layout.cpp)
    target_include_directories(lbm3d_layout PRIVATE Source/Model)
    target_link_libraries(lbm3d_layout PRIVATE AMReX::amrex_3d)
    add_dependencies(exaflow_preprocess_objects lbm3d_layout)
    install(TARGETS lbm3d_layout RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT Runtime)

    install(FILES Examples/ChannelWMLES/perturbed.inputs
        DESTINATION ${CMAKE_INSTALL_DATADIR}/exaflow/ChannelWMLES COMPONENT Runtime)
    # Reuse the exact high-Re validation inputs, with the 500-step check first.
    set(high_re_dir Benchmarks/ChannelWMLES/high_re_20261216)
    install(FILES
        ${high_re_dir}/long/pre.inputs
        ${high_re_dir}/h35/short.inputs
        ${high_re_dir}/h35/t10.inputs
        ${high_re_dir}/h35/t60.inputs
        ${high_re_dir}/long/t70.inputs
        ${high_re_dir}/long/t80.inputs
        ${high_re_dir}/long/t110.inputs
        ${high_re_dir}/long/t140.inputs
        DESTINATION ${CMAKE_INSTALL_DATADIR}/exaflow/ChannelWMLES/Re5200 COMPONENT Runtime)
    # The reversed streak follows a different restart chain after t60.
    install(FILES
        ${high_re_dir}/reverse/pre.inputs
        ${high_re_dir}/h35/short.inputs
        ${high_re_dir}/h35/t10.inputs
        ${high_re_dir}/h35/t60.inputs
        ${high_re_dir}/reverse/t140.inputs
        ${high_re_dir}/reverse/t170.inputs
        ${high_re_dir}/reverse/t200.inputs
        DESTINATION ${CMAKE_INSTALL_DATADIR}/exaflow/ChannelWMLES/Re5200/reverse COMPONENT Runtime)
    install(DIRECTORY Examples/TGV3D Examples/SquareDuct Examples/FixedSTL
        Examples/NonconvexSTL Examples/RefinedTGV Examples/RefinedSphere3D
        DESTINATION ${CMAKE_INSTALL_DATADIR}/exaflow COMPONENT Runtime)
    add_library(lbm3d_tgv3d_case STATIC
        Benchmarks/TGV3D/PreprocessCase.cpp)
    target_include_directories(lbm3d_tgv3d_case PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/Benchmarks/TGV3D
        ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess)
    target_link_libraries(lbm3d_tgv3d_case PUBLIC lbm3d_caseio)

    add_library(lbm3d_channel_case STATIC
        Benchmarks/ChannelWMLES/PreprocessCase.cpp)
    target_include_directories(lbm3d_channel_case PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/Benchmarks/ChannelWMLES
        ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess)
    target_link_libraries(lbm3d_channel_case PUBLIC lbm3d_caseio)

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
    target_link_libraries(exaflow_preprocess_objects PUBLIC
        lbm3d_tgv3d_case lbm3d_channel_case lbm3d_square_duct_case lbm3d_sphere3d_case)
endif ()
target_link_libraries(exaflow_preprocess_objects PUBLIC OpenMP::OpenMP_CXX)
add_executable(exaflow_preprocess Source/Input/ConfigEntry.cpp)
target_link_libraries(exaflow_preprocess PRIVATE exaflow_preprocess_objects)
add_executable(lbm3d_preprocess_contract EXCLUDE_FROM_ALL Tests/Core/ContractInput.cpp)
target_link_libraries(lbm3d_preprocess_contract PRIVATE exaflow_preprocess_objects)
install(TARGETS exaflow_preprocess RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT Runtime)

add_executable(lbm3d_population_gradient_plan_contract EXCLUDE_FROM_ALL
    Tests/IBM/population_gradient_plan.cpp
    Source/Preprocess/PopulationGradientPlan.cpp)
target_include_directories(lbm3d_population_gradient_plan_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess)
target_compile_options(lbm3d_population_gradient_plan_contract PRIVATE -UNDEBUG)

add_executable(lbm3d_stl_shard_contract EXCLUDE_FROM_ALL
    Tests/Preprocess/stl_shard.cpp
    Source/Preprocess/StlSurface.cpp)
target_include_directories(lbm3d_stl_shard_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess)
target_link_libraries(lbm3d_stl_shard_contract PRIVATE AMReX::amrex_3d)
target_compile_options(lbm3d_stl_shard_contract PRIVATE -UNDEBUG)

add_executable(lbm3d_surface_intersection_contract EXCLUDE_FROM_ALL
    Tests/Preprocess/surface_intersection.cpp
    Source/Preprocess/SurfaceIntersection.cpp)
target_include_directories(lbm3d_surface_intersection_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess)
target_compile_options(lbm3d_surface_intersection_contract PRIVATE -UNDEBUG)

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

add_executable(lbm3d_eb_package_contract EXCLUDE_FROM_ALL
    Tests/Preprocess/eb_package.cpp
    Source/Preprocess/EbAudit.cpp
    Source/Preprocess/EbTransport.cpp
    Source/Preprocess/DistributedRecords.cpp)
target_include_directories(lbm3d_eb_package_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess)
target_link_libraries(lbm3d_eb_package_contract PRIVATE lbm3d_caseio)
if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_library(lbm3d_eb_profile MODULE EXCLUDE_FROM_ALL Tests/Preprocess/eb_rank_profile.cpp)
    target_link_libraries(lbm3d_eb_profile PRIVATE MPI::MPI_CXX)
    add_dependencies(lbm3d_eb_package_contract lbm3d_eb_profile)
endif()
add_executable(lbm3d_plane_reference EXCLUDE_FROM_ALL Tests/Preprocess/plane_reference.cpp)
target_link_libraries(lbm3d_plane_reference PRIVATE AMReX::amrex_3d)
