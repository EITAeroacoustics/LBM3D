cmake_minimum_required(VERSION 3.25)
project(ExaFlowFWH LANGUAGES C CXX)

# Standalone, opt-in worker. No Python headers or solver library are needed.
if (NOT DEFINED HDF5_USE_STATIC_LIBRARIES AND NOT HDF5_NO_FIND_PACKAGE_CONFIG_FILE
        AND (HDF5_DIR OR HDF5_ROOT OR DEFINED ENV{HDF5_DIR} OR DEFINED ENV{HDF5_ROOT}))
    find_package(HDF5 CONFIG QUIET COMPONENTS C)
    if (TARGET hdf5-static AND NOT TARGET hdf5-shared)
        set(HDF5_USE_STATIC_LIBRARIES ON)
    endif ()
endif ()
find_package(AMReX REQUIRED)
if (NOT TARGET AMReX::amrex_3d OR NOT AMReX_PRECISION STREQUAL "DOUBLE"
        OR AMReX_HIP OR AMReX_SYCL)
    message(FATAL_ERROR "FW-H kernels require 3D FP64 CPU or CUDA AMReX")
endif ()
if (AMReX_CUDA)
    enable_language(CUDA)
    include(AMReXTargetHelpers)
endif ()
add_executable(exaflow_fwh_kernels Kernels.cpp)
target_link_libraries(exaflow_fwh_kernels PRIVATE AMReX::amrex_3d)
if (AMReX_CUDA)
    # The installed CUDA AMReX may export fast math through its interface.
    # Remove it locally in this standalone worker build, preserving other flags.
    get_target_property(options AMReX::amrex_3d INTERFACE_COMPILE_OPTIONS)
    if (options)
        string(REPLACE "--use_fast_math" "" options "${options}")
        set_property(TARGET AMReX::amrex_3d PROPERTY INTERFACE_COMPILE_OPTIONS "${options}")
    endif ()
    setup_target_for_cuda_compilation(exaflow_fwh_kernels)
    target_compile_options(exaflow_fwh_kernels PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;-Xcompiler=-fno-fast-math,-ffp-contract=off>)
else ()
    target_compile_options(exaflow_fwh_kernels PRIVATE -fno-fast-math -ffp-contract=off)
endif ()
