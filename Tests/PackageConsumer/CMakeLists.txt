cmake_minimum_required(VERSION 3.25)

project(LBM3DPackageConsumer LANGUAGES CXX)

find_package(LBM3D 0.2.0 EXACT CONFIG REQUIRED)

# Both backends install a flat public include directory. Compile one translation
# unit per installed header so a preceding include cannot hide a missing dependency.
get_target_property(public_dir LBM3D::caseio INTERFACE_INCLUDE_DIRECTORIES)
foreach (retired IN ITEMS Driver.H EbWallGuard.H)
    if (EXISTS "${public_dir}/${retired}" OR IS_SYMLINK "${public_dir}/${retired}")
        message(FATAL_ERROR "Retired ${retired} found. Install the SDK into a clean prefix.")
    endif ()
endforeach ()
file(GLOB public_headers LIST_DIRECTORIES false RELATIVE "${public_dir}" CONFIGURE_DEPENDS
    "${public_dir}/*")
list(FILTER public_headers INCLUDE REGEX "\\.(H|h|hh|hpp|hxx|cuh)$")
if (NOT public_headers)
    message(FATAL_ERROR "No LBM3D public headers found in ${public_dir}")
endif ()
add_library(lbm3d_package_public_headers OBJECT)
set_target_properties(lbm3d_package_public_headers PROPERTIES UNITY_BUILD OFF)
foreach (header IN LISTS public_headers)
    set(unit "${CMAKE_CURRENT_BINARY_DIR}/headers/${header}.cpp")
    file(CONFIGURE OUTPUT "${unit}" CONTENT "#include <@header@>\n" @ONLY)
    target_sources(lbm3d_package_public_headers PRIVATE "${unit}")
endforeach ()

add_executable(lbm3d_package_caseio_link caseio_link.cpp sponge_header.cpp)
target_link_libraries(lbm3d_package_caseio_link PRIVATE LBM3D::caseio)
if (TARGET LBM3D::solver)
    enable_language(CUDA)
    include(AMReXTargetHelpers)
    target_link_libraries(lbm3d_package_public_headers PRIVATE LBM3D::caseio LBM3D::solver)
    setup_target_for_cuda_compilation(lbm3d_package_public_headers)
    setup_target_for_cuda_compilation(lbm3d_package_caseio_link)
    add_executable(lbm3d_package_regions regions.cpp)
    target_link_libraries(lbm3d_package_regions PRIVATE LBM3D::solver)
    setup_target_for_cuda_compilation(lbm3d_package_regions)
    add_executable(lbm3d_package_kernel kernel.cpp)
    target_link_libraries(lbm3d_package_kernel PRIVATE LBM3D::kernel)
    setup_target_for_cuda_compilation(lbm3d_package_kernel)
    add_executable(lbm3d_package_consumer main.cpp)
    target_link_libraries(lbm3d_package_consumer PRIVATE LBM3D::solver)
    setup_target_for_cuda_compilation(lbm3d_package_consumer)
    add_executable(lbm3d_package_observer observer.cpp VelocityObserver.cpp)
    target_link_libraries(lbm3d_package_observer PRIVATE LBM3D::solver)
    setup_target_for_cuda_compilation(lbm3d_package_observer)
    add_executable(lbm3d_package_sponge_consumer sponge.cpp)
    target_link_libraries(lbm3d_package_sponge_consumer PRIVATE LBM3D::solver)
    setup_target_for_cuda_compilation(lbm3d_package_sponge_consumer)
    add_executable(lbm3d_package_hierarchy_consumer hierarchy.cpp)
    target_link_libraries(lbm3d_package_hierarchy_consumer PRIVATE LBM3D::hierarchy)
    setup_target_for_cuda_compilation(lbm3d_package_hierarchy_consumer)
    add_executable(lbm3d_package_ibm_consumer ibm.cpp)
    target_link_libraries(lbm3d_package_ibm_consumer PRIVATE LBM3D::ibm)
    setup_target_for_cuda_compilation(lbm3d_package_ibm_consumer)
    add_executable(lbm3d_package_fwh_consumer fwh.cpp)
    target_link_libraries(lbm3d_package_fwh_consumer PRIVATE LBM3D::fwh)
    setup_target_for_cuda_compilation(lbm3d_package_fwh_consumer)
endif ()

if (NOT TARGET LBM3D::solver)
    target_link_libraries(lbm3d_package_public_headers PRIVATE LBM3D::caseio_writer)
    add_executable(lbm3d_package_preprocess_consumer preprocess.cpp)
    target_link_libraries(lbm3d_package_preprocess_consumer PRIVATE LBM3D::caseio_writer)
endif ()

enable_testing()
find_program(LBM3D_TEST_MPIEXEC NAMES mpirun mpiexec)
add_test(NAME installed_caseio_link COMMAND lbm3d_package_caseio_link)
if (TARGET LBM3D::solver)
    add_test(NAME installed_regions
        COMMAND lbm3d_package_regions ${CMAKE_CURRENT_SOURCE_DIR}/rotors.inputs)
    add_test(NAME installed_kernel_both_parities
        COMMAND lbm3d_package_kernel ${CMAKE_CURRENT_SOURCE_DIR}/inputs)
    add_test(NAME installed_solver_rest_state
        COMMAND lbm3d_package_consumer ${CMAKE_CURRENT_SOURCE_DIR}/inputs)
    add_test(NAME installed_velocity_observer
        COMMAND lbm3d_package_observer ${CMAKE_CURRENT_SOURCE_DIR}/inputs)
    add_test(NAME installed_solver_sparse_sponge
        COMMAND lbm3d_package_sponge_consumer)
    if (LBM3D_TEST_MPIEXEC)
        add_test(NAME installed_solver_partial_sponge_rejected
            COMMAND ${CMAKE_COMMAND}
                -DTEST_MPIEXEC=${LBM3D_TEST_MPIEXEC}
                -DTEST_BINARY=$<TARGET_FILE:lbm3d_package_sponge_consumer>
                -DTEST_OPTION=test.rank_zero_sponge_only=1
                "-DEXPECTED_ERROR=CaseDefinition.sponge_strength must be present on every MPI rank"
                -P ${CMAKE_CURRENT_SOURCE_DIR}/check_invalid_sponge.cmake)
        set_tests_properties(installed_solver_partial_sponge_rejected
            PROPERTIES TIMEOUT 30)
        add_test(NAME installed_solver_misowned_sponge_rejected
            COMMAND ${CMAKE_COMMAND}
                -DTEST_MPIEXEC=${LBM3D_TEST_MPIEXEC}
                -DTEST_BINARY=$<TARGET_FILE:lbm3d_package_sponge_consumer>
                -DTEST_OPTION=test.misowned_sponge=1
                "-DEXPECTED_ERROR=Sparse sponge patch must belong to one local distribution box"
                -P ${CMAKE_CURRENT_SOURCE_DIR}/check_invalid_sponge.cmake)
        set_tests_properties(installed_solver_misowned_sponge_rejected
            PROPERTIES TIMEOUT 30)
        add_test(NAME installed_solver_nodal_grid_rejected
            COMMAND ${CMAKE_COMMAND}
                -DTEST_MPIEXEC=${LBM3D_TEST_MPIEXEC}
                -DTEST_BINARY=$<TARGET_FILE:lbm3d_package_sponge_consumer>
                -DTEST_OPTION=test.nodal_grid=1
                "-DEXPECTED_ERROR=GridLayout boxes must be cell-centered"
                -P ${CMAKE_CURRENT_SOURCE_DIR}/check_invalid_sponge.cmake)
        set_tests_properties(installed_solver_nodal_grid_rejected
            PROPERTIES TIMEOUT 30)
        add_test(NAME installed_solver_nodal_sponge_rejected
            COMMAND ${CMAKE_COMMAND}
                -DTEST_MPIEXEC=${LBM3D_TEST_MPIEXEC}
                -DTEST_BINARY=$<TARGET_FILE:lbm3d_package_sponge_consumer>
                -DTEST_OPTION=test.nodal_sponge=1
                "-DEXPECTED_ERROR=CaseDefinition.sponge_strength must use cell-centered boxes"
                -P ${CMAKE_CURRENT_SOURCE_DIR}/check_invalid_sponge.cmake)
        set_tests_properties(installed_solver_nodal_sponge_rejected
            PROPERTIES TIMEOUT 30)
        add_test(NAME installed_solver_fast_sponge_reference_rejected
            COMMAND ${CMAKE_COMMAND}
                -DTEST_MPIEXEC=${LBM3D_TEST_MPIEXEC}
                -DTEST_BINARY=$<TARGET_FILE:lbm3d_package_sponge_consumer>
                -DTEST_OPTION=test.invalid_reference_speed=1
                "-DEXPECTED_ERROR=CaseDefinition.sponge_reference needs positive finite density and finite lattice speed below 0.3"
                -P ${CMAKE_CURRENT_SOURCE_DIR}/check_invalid_sponge.cmake)
        set_tests_properties(installed_solver_fast_sponge_reference_rejected
            PROPERTIES TIMEOUT 30)
    endif ()
    add_test(NAME installed_hierarchy_rest_state
        COMMAND lbm3d_package_hierarchy_consumer)
    add_test(NAME installed_ibm_link COMMAND lbm3d_package_ibm_consumer)
    add_test(NAME installed_fwh_link COMMAND lbm3d_package_fwh_consumer)
endif ()
if (NOT TARGET LBM3D::solver)
    add_test(NAME installed_caseio_preprocess
        COMMAND lbm3d_package_preprocess_consumer ${CMAKE_CURRENT_SOURCE_DIR}/inputs
            package.path=${CMAKE_CURRENT_BINARY_DIR}/external-case)
    add_test(NAME installed_caseio_preprocess_refined
        COMMAND lbm3d_package_preprocess_consumer ${CMAKE_CURRENT_SOURCE_DIR}/inputs
            package.path=${CMAKE_CURRENT_BINARY_DIR}/external-case test.refined_writer=1)
    if (LBM3D_TEST_MPIEXEC)
        add_test(NAME installed_caseio_callback_failure
            COMMAND ${LBM3D_TEST_MPIEXEC} -np 2 $<TARGET_FILE:lbm3d_package_preprocess_consumer>
                ${CMAKE_CURRENT_SOURCE_DIR}/inputs
                package.path=${CMAKE_CURRENT_BINARY_DIR}/external-case test.fail_fill=1)
        set_tests_properties(installed_caseio_callback_failure PROPERTIES TIMEOUT 30)
    endif ()
endif ()
