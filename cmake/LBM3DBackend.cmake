# Shared by the source build and the installed SDK. Return the diagnostic
# so find_package(LBM3D QUIET) can reject a mismatch without a fatal error.
function(lbm3d_backend_error backend result)
    set(reason "")
    if (NOT TARGET AMReX::amrex_3d OR NOT AMReX_MPI
            OR NOT AMReX_PRECISION STREQUAL "DOUBLE")
        set(reason "LBM3D requires the matching 3D MPI DOUBLE AMReX build")
    elseif (NOT AMReX_HDF5 OR (DEFINED HDF5_IS_PARALLEL AND NOT HDF5_IS_PARALLEL)
            OR (DEFINED HDF5_ENABLE_PARALLEL AND NOT HDF5_ENABLE_PARALLEL))
        set(reason "LBM3D requires AMReX with parallel HDF5")
    elseif (backend STREQUAL "OPENMP")
        if (NOT AMReX_OMP OR NOT AMReX_EB OR AMReX_CUDA OR AMReX_HIP OR AMReX_SYCL)
            set(reason "LBM3D preprocessing requires the matching CPU/OpenMP AMReX build with EB")
        elseif (NOT AMReX_MPI_THREAD_MULTIPLE)
            set(reason "LBM3D preprocessing requires CPU AMReX built with -DAMReX_MPI_THREAD_MULTIPLE=ON")
        endif ()
    elseif (backend STREQUAL "OPENMP_SOLVER")
        if (NOT AMReX_OMP OR AMReX_CUDA OR AMReX_HIP OR AMReX_SYCL)
            set(reason "LBM3D solver requires the matching CPU/OpenMP AMReX build")
        endif ()
    elseif (NOT backend STREQUAL "CUDA" OR NOT AMReX_CUDA)
        set(reason "LBM3D solver requires the matching CUDA AMReX build")
    endif ()
    if (NOT reason AND NOT backend STREQUAL "OPENMP" AND
            (NOT AMReX_PARTICLES OR NOT AMReX_PARTICLES_PRECISION STREQUAL "DOUBLE"))
        set(reason "Sampling requires AMReX with double-precision particle interpolation")
    endif ()
    if (NOT reason)
        # FindMPI's MPI_*_VERSION describes the standard, not the vendor release.
        include(CheckCXXSourceCompiles)
        include(CMakePushCheckState)
        cmake_push_check_state(RESET)
        set(CMAKE_REQUIRED_LIBRARIES MPI::MPI_CXX)
        set(CMAKE_REQUIRED_QUIET TRUE)
        unset(LBM3D_OPENMPI_MATCH CACHE)
        check_cxx_source_compiles([=[
            #include <mpi.h>
            #if OMPI_MAJOR_VERSION != 5 || OMPI_MINOR_VERSION != 0 || OMPI_RELEASE_VERSION != 11
            #error incompatible Open MPI headers
            #endif
            int main() {
                char library[MPI_MAX_LIBRARY_VERSION_STRING];
                int length;
                return MPI_Get_library_version(library, &length);
            }
        ]=] LBM3D_OPENMPI_MATCH)
        cmake_pop_check_state()
        if (NOT LBM3D_OPENMPI_MATCH)
            set(reason "LBM3D requires Open MPI 5.0.11. Check MPI_CXX_COMPILER and the AMReX prefix.")
        endif ()
    endif ()
    set(${result} "${reason}" PARENT_SCOPE)
endfunction()
