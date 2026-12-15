cmake_minimum_required(VERSION 3.25)

project(LBM3DPackageConsumer LANGUAGES CXX)

find_package(LBM3D 0.1 CONFIG REQUIRED)
add_executable(lbm3d_package_caseio_link caseio_link.cpp sponge_header.cpp)
target_link_libraries(lbm3d_package_caseio_link PRIVATE LBM3D::caseio)
if (TARGET LBM3D::solver)
    enable_language(CUDA)
    include(AMReXTargetHelpers)
    setup_target_for_cuda_compilation(lbm3d_package_caseio_link)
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
endif ()

if (NOT TARGET LBM3D::solver)
    add_executable(lbm3d_package_preprocess_consumer preprocess.cpp)
    target_link_libraries(lbm3d_package_preprocess_consumer PRIVATE LBM3D::caseio_writer)
endif ()

enable_testing()
add_test(NAME installed_caseio_link COMMAND lbm3d_package_caseio_link)
if (TARGET LBM3D::solver)
    add_test(NAME installed_solver_rest_state
        COMMAND lbm3d_package_consumer ${CMAKE_CURRENT_SOURCE_DIR}/inputs)
    add_test(NAME installed_velocity_observer
        COMMAND lbm3d_package_observer ${CMAKE_CURRENT_SOURCE_DIR}/inputs)
    add_test(NAME installed_solver_sparse_sponge
        COMMAND lbm3d_package_sponge_consumer)
    find_program(LBM3D_TEST_MPIEXEC NAMES mpirun mpiexec)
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
endif ()
if (NOT TARGET LBM3D::solver)
    add_test(NAME installed_caseio_preprocess
        COMMAND lbm3d_package_preprocess_consumer ${CMAKE_CURRENT_SOURCE_DIR}/inputs
            package.path=${CMAKE_CURRENT_BINARY_DIR}/external-case)
endif ()
