option(LBM_BUILD_BENCHMARK_CASES "Include channel, TGV, square-duct and sphere preprocessing cases" ON)

# The standalone geometry contract relies on assert even in Release builds.
add_executable(lbm3d_p3_geometry EXCLUDE_FROM_ALL Tests/FWH/P3Geometry.cpp)
target_include_directories(lbm3d_p3_geometry PRIVATE Source/Sampling)
target_compile_features(lbm3d_p3_geometry PRIVATE cxx_std_17)
target_compile_options(lbm3d_p3_geometry PRIVATE -UNDEBUG)

# CPU preprocessing can disable either index independently.
option(LBM_STL_DENSE_BINS "Group local STL candidates with AMReX DenseBins" ON)
option(LBM_SUPPORT_DENSE_BINS "Index surface sampling obstacles with AMReX DenseBins" ON)

# Production and contracts share the CPU transport and STL implementations.
add_library(lbm3d_distributed_records STATIC Source/Preprocess/DistributedRecords.cpp)
target_include_directories(lbm3d_distributed_records PUBLIC Source/Preprocess PRIVATE Source/Case)
target_link_libraries(lbm3d_distributed_records PUBLIC AMReX::amrex_3d)

add_library(lbm3d_stl STATIC
    Source/Preprocess/StlSurface.cpp
    Source/Preprocess/DistributedSurfaceValidation.cpp
    Source/Preprocess/DistributedSurfaceIntersection.cpp
    Source/Preprocess/SurfaceIntersection.cpp)
target_compile_definitions(lbm3d_stl PRIVATE
    $<$<BOOL:${LBM_STL_DENSE_BINS}>:LBM_STL_DENSE_BINS>)
target_include_directories(lbm3d_stl PUBLIC Source/Preprocess)
target_link_libraries(lbm3d_stl PRIVATE lbm3d_distributed_records PUBLIC AMReX::amrex_3d)

if (AMReX_EB)
    add_executable(lbm3d_eb_transport_contract EXCLUDE_FROM_ALL
        Tests/Preprocess/eb_transport.cpp
        Source/Preprocess/EbTransport.cpp)
    target_include_directories(lbm3d_eb_transport_contract PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/Source/Case
        ${CMAKE_CURRENT_SOURCE_DIR}/Source/Model)
    target_link_libraries(lbm3d_eb_transport_contract PRIVATE lbm3d_distributed_records)
endif ()
add_executable(lbm3d_distributed_records_contract EXCLUDE_FROM_ALL
    Tests/Preprocess/distributed_records.cpp)
target_include_directories(lbm3d_distributed_records_contract PRIVATE Source/Case)
target_link_libraries(lbm3d_distributed_records_contract PRIVATE lbm3d_distributed_records)

add_executable(lbm3d_preprocess_capacity_contract EXCLUDE_FROM_ALL
    Tests/Preprocess/capacity.cpp)
target_include_directories(lbm3d_preprocess_capacity_contract PRIVATE
    Source/Preprocess Source/Model)
target_link_libraries(lbm3d_preprocess_capacity_contract PRIVATE AMReX::amrex_3d)

add_library(exaflow_preprocess_objects OBJECT
    Source/Sampling/SurfaceSupport.cpp
    Source/Preprocess/preprocess.cpp
    Source/Preprocess/CaseRegistry.cpp
    Source/Preprocess/PreprocessInput.cpp
    Source/Preprocess/EbSurface.cpp
    Source/Preprocess/EbGeometry.cpp
    Source/Preprocess/EbAudit.cpp
    Source/Preprocess/EbSamplePlan.cpp
    Source/Preprocess/EbTransport.cpp
    Source/Preprocess/PreprocessCapacity.cpp
    Source/Preprocess/PreprocessGrid.cpp
    Source/Preprocess/SolidCoarsening.cpp
    Source/Preprocess/TaggedGrid.cpp
    Source/Preprocess/UniformCase.cpp
    Source/Preprocess/PopulationGradientPlan.cpp)
target_include_directories(exaflow_preprocess_objects PRIVATE Source/Sampling)
target_link_libraries(exaflow_preprocess_objects PUBLIC lbm3d_input lbm3d_caseio_writer
    lbm3d_distributed_records lbm3d_stl)
target_compile_definitions(exaflow_preprocess_objects PRIVATE
    $<$<BOOL:${LBM_SUPPORT_DENSE_BINS}>:LBM_SUPPORT_DENSE_BINS>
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
    install(DIRECTORY Examples/ChannelWMLES/W22
        DESTINATION ${CMAKE_INSTALL_DATADIR}/exaflow/ChannelWMLES COMPONENT Runtime)
    # Keep both restart chains self-contained, sharing inputs through t60.
    set(high_re_dir Benchmarks/ChannelWMLES/high_re_20261216)
    set(high_re_dest ${CMAKE_INSTALL_DATADIR}/exaflow/ChannelWMLES/Re5200)
    install(FILES Examples/ChannelWMLES/W22/h35.inputs
        DESTINATION ${high_re_dest} RENAME pre.inputs COMPONENT Runtime)
    install(FILES Examples/ChannelWMLES/W22/reverse.inputs
        DESTINATION ${high_re_dest}/reverse RENAME pre.inputs COMPONENT Runtime)
    foreach(dest IN ITEMS ${high_re_dest} ${high_re_dest}/reverse)
        install(FILES ${high_re_dir}/h35/short.inputs
            ${high_re_dir}/h35/t10.inputs ${high_re_dir}/h35/t60.inputs
            DESTINATION ${dest} COMPONENT Runtime)
    endforeach()
    install(FILES ${high_re_dir}/long/t70.inputs ${high_re_dir}/long/t80.inputs
        ${high_re_dir}/long/t110.inputs ${high_re_dir}/long/t140.inputs
        DESTINATION ${high_re_dest} COMPONENT Runtime)
    install(FILES ${high_re_dir}/reverse/t140.inputs
        ${high_re_dir}/reverse/t170.inputs ${high_re_dir}/reverse/t200.inputs
        DESTINATION ${high_re_dest}/reverse COMPONENT Runtime)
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
add_executable(exaflow_fwh_pack Postprocess/FWH/Pack.cpp)
target_link_libraries(exaflow_fwh_pack PRIVATE lbm3d_caseio)
install(TARGETS exaflow_fwh_pack RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT Runtime)
install(TARGETS exaflow_preprocess RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT Runtime)

add_executable(lbm3d_population_gradient_plan_contract EXCLUDE_FROM_ALL
    Tests/IBM/population_gradient_plan.cpp
    Source/Preprocess/PopulationGradientPlan.cpp)
target_include_directories(lbm3d_population_gradient_plan_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Case
    ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess)
target_link_libraries(lbm3d_population_gradient_plan_contract PRIVATE AMReX::amrex_3d)
target_compile_options(lbm3d_population_gradient_plan_contract PRIVATE -UNDEBUG)

foreach(contract IN ITEMS stl_shard surface_intersection distributed_surface_validation)
    add_executable(lbm3d_${contract}_contract EXCLUDE_FROM_ALL Tests/Preprocess/${contract}.cpp)
    target_link_libraries(lbm3d_${contract}_contract PRIVATE lbm3d_stl)
    target_compile_options(lbm3d_${contract}_contract PRIVATE -UNDEBUG)
endforeach()

add_executable(lbm3d_eb_package_contract EXCLUDE_FROM_ALL
    Tests/Preprocess/eb_package.cpp
    Source/Preprocess/EbAudit.cpp
    Source/Preprocess/EbTransport.cpp)
target_link_libraries(lbm3d_eb_package_contract PRIVATE lbm3d_caseio_writer lbm3d_distributed_records)
if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Only the T70 contract wraps driver and metadata setup and dataset
    # closes. Keep fault injection out of production and installed libraries.
    add_executable(lbm3d_archive_contract EXCLUDE_FROM_ALL
        Tests/Preprocess/archive_contract.cpp)
    target_link_libraries(lbm3d_archive_contract PRIVATE lbm3d_caseio)
    target_link_options(lbm3d_archive_contract PRIVATE
        "LINKER:--wrap=H5Pset_userblock" "LINKER:--wrap=H5Pset_fapl_mpio"
        "LINKER:--wrap=H5Screate" "LINKER:--wrap=H5Pclose" "LINKER:--wrap=H5Aclose"
        "LINKER:--wrap=H5Dclose")
    add_dependencies(lbm3d_eb_package_contract lbm3d_archive_contract)

    add_library(lbm3d_eb_profile MODULE EXCLUDE_FROM_ALL Tests/Preprocess/eb_rank_profile.cpp)
    target_link_libraries(lbm3d_eb_profile PRIVATE MPI::MPI_CXX)
    add_dependencies(lbm3d_eb_package_contract lbm3d_eb_profile)
endif()
add_executable(lbm3d_plane_reference EXCLUDE_FROM_ALL Tests/Preprocess/plane_reference.cpp)
target_link_libraries(lbm3d_plane_reference PRIVATE AMReX::amrex_3d)
