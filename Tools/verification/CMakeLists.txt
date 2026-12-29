add_executable(lbm3d_compare_state compare_state.cpp)
# Offline HDF5 reads do not use solver or CUDA symbols. Keep MPI after
# static Parallel HDF5 so the verification tool also links with --as-needed.
find_package(HDF5 REQUIRED COMPONENTS C)
find_package(MPI REQUIRED COMPONENTS C)
target_compile_features(lbm3d_compare_state PRIVATE cxx_std_17)
target_include_directories(lbm3d_compare_state PRIVATE "${PROJECT_SOURCE_DIR}/Tests/Core")
target_link_libraries(lbm3d_compare_state PRIVATE HDF5::HDF5 MPI::MPI_C)
install(TARGETS lbm3d_compare_state RUNTIME DESTINATION verification/bin COMPONENT Verification)
install(FILES exaflow_verify.py DESTINATION verification/bin COMPONENT Verification)

set(verify_data verification/share/exaflow/benchmarks)
install(FILES ${PROJECT_SOURCE_DIR}/Benchmarks/TGV3D/T08_gpu_smoke.py ${PROJECT_SOURCE_DIR}/Benchmarks/TGV3D/compare_field_summary.py
    ${PROJECT_SOURCE_DIR}/Benchmarks/TGV3D/plane_hdf5.py
    ${PROJECT_SOURCE_DIR}/Postprocess/FWH/mpio.py
    ${PROJECT_SOURCE_DIR}/Benchmarks/TGV3D/rank_gpu.py
    ${PROJECT_SOURCE_DIR}/Benchmarks/TGV3D/mpi_log.py
    DESTINATION ${verify_data}/TGV3D COMPONENT Verification)
install(FILES ${PROJECT_SOURCE_DIR}/Benchmarks/SquareDuct/T14_square_duct.py
    DESTINATION ${verify_data}/SquareDuct COMPONENT Verification)
install(FILES ${PROJECT_SOURCE_DIR}/Benchmarks/SquareDuctScaling/T16_square_duct_scaling.py
    ${PROJECT_SOURCE_DIR}/Benchmarks/SquareDuctScaling/compare_scaling.py
    ${PROJECT_SOURCE_DIR}/Benchmarks/SquareDuctScaling/grids.json ${PROJECT_SOURCE_DIR}/Benchmarks/SquareDuctScaling/workstation.json
    DESTINATION ${verify_data}/SquareDuctScaling COMPONENT Verification)
