cmake_minimum_required(VERSION 3.25)

project(LBM3DPackageConsumer LANGUAGES CXX)

find_package(LBM3D 0.1 CONFIG REQUIRED)
if (TARGET LBM3D::solver)
    enable_language(CUDA)
    include(AMReXTargetHelpers)
    add_executable(lbm3d_package_consumer main.cpp)
    target_link_libraries(lbm3d_package_consumer PRIVATE LBM3D::solver)
    setup_target_for_cuda_compilation(lbm3d_package_consumer)
endif ()

add_executable(lbm3d_package_preprocess_consumer preprocess.cpp)
target_link_libraries(lbm3d_package_preprocess_consumer PRIVATE LBM3D::caseio)
if (TARGET LBM3D::solver)
    setup_target_for_cuda_compilation(lbm3d_package_preprocess_consumer)
endif ()

enable_testing()
if (TARGET LBM3D::solver)
    add_test(NAME installed_solver_rest_state
        COMMAND lbm3d_package_consumer ${CMAKE_CURRENT_SOURCE_DIR}/inputs)
endif ()
add_test(NAME installed_caseio_preprocess
    COMMAND lbm3d_package_preprocess_consumer ${CMAKE_CURRENT_SOURCE_DIR}/inputs
        package.path=${CMAKE_CURRENT_BINARY_DIR}/external-case)
