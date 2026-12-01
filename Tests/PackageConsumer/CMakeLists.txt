cmake_minimum_required(VERSION 3.25)

project(LBM3DPackageConsumer LANGUAGES CXX)

find_package(LBM3D 0.1 CONFIG REQUIRED)
enable_language(CUDA)
include(AMReXTargetHelpers)

add_executable(lbm3d_package_consumer main.cpp)
target_link_libraries(lbm3d_package_consumer PRIVATE LBM3D::solver)
setup_target_for_cuda_compilation(lbm3d_package_consumer)
