if (LBM_BUILD_PREPROCESS)
    option(LBM_BUILD_BENCHMARK_CASES "Include TGV, square-duct and sphere preprocessing cases" ON)
    add_executable(lbm3d_distributed_records_contract EXCLUDE_FROM_ALL
        Tests/Preprocess/distributed_records.cpp
        Source/Preprocess/DistributedRecords.cpp)
    target_include_directories(lbm3d_distributed_records_contract PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess)
    target_link_libraries(lbm3d_distributed_records_contract PRIVATE
        AMReX::amrex_3d)
    if (AMReX_CUDA)
        setup_target_for_cuda_compilation(lbm3d_distributed_records_contract)
    endif ()
    add_executable(lbm3d_preprocess
        Source/Preprocess/preprocess.cpp
        Source/Preprocess/UniformCase.cpp
        Source/Preprocess/SurfelGeometry.cpp
        Source/Preprocess/SurfelGeneration.cpp
        Source/Preprocess/SurfaceBoxCandidates.cpp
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
        ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess
        ${CMAKE_CURRENT_SOURCE_DIR}/Source/LBM3D)
    target_link_libraries(lbm3d_preprocess PRIVATE lbm3d_caseio Threads::Threads)
    target_compile_definitions(lbm3d_preprocess PRIVATE
        LBM_HAS_BENCHMARK_CASES=$<BOOL:${LBM_BUILD_BENCHMARK_CASES}>)
    if (LBM_BUILD_BENCHMARK_CASES)
        add_library(lbm3d_tgv3d_case STATIC
            Benchmarks/TGV3D/PreprocessCase.cpp)
        target_include_directories(lbm3d_tgv3d_case PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}/Benchmarks/TGV3D
            ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess
            ${CMAKE_CURRENT_SOURCE_DIR}/Source/Case)
        target_link_libraries(lbm3d_tgv3d_case PUBLIC AMReX::amrex_3d)
        if (AMReX_CUDA)
            setup_target_for_cuda_compilation(lbm3d_tgv3d_case)
        endif ()

        add_library(lbm3d_square_duct_case STATIC
            Benchmarks/SquareDuct/PreprocessCase.cpp)
        target_include_directories(lbm3d_square_duct_case PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}/Benchmarks/SquareDuct
            ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess
            ${CMAKE_CURRENT_SOURCE_DIR}/Source/Case)
        target_link_libraries(lbm3d_square_duct_case PUBLIC AMReX::amrex_3d)
        if (AMReX_CUDA)
            setup_target_for_cuda_compilation(lbm3d_square_duct_case)
        endif ()

        add_library(lbm3d_sphere3d_case STATIC
            Benchmarks/Sphere3D/PreprocessCase.cpp)
        target_include_directories(lbm3d_sphere3d_case PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}/Benchmarks/Sphere3D
            ${CMAKE_CURRENT_SOURCE_DIR}/Source/Preprocess
            ${CMAKE_CURRENT_SOURCE_DIR}/Source/Case)
        target_link_libraries(lbm3d_sphere3d_case PUBLIC AMReX::amrex_3d)
        if (AMReX_CUDA)
            setup_target_for_cuda_compilation(lbm3d_sphere3d_case)
        endif ()
        target_link_libraries(lbm3d_preprocess PRIVATE
            lbm3d_tgv3d_case lbm3d_square_duct_case lbm3d_sphere3d_case)
    endif ()
    if (AMReX_CUDA)
        setup_target_for_cuda_compilation(lbm3d_preprocess)
        set(preprocess_cuda_release_options
            $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CUDA>>:-O3>
            $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CUDA>>:-DNDEBUG>
            $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CUDA>>:-Xcompiler=-O3>)
        target_compile_options(lbm3d_caseio PRIVATE
            ${preprocess_cuda_release_options})
        target_compile_options(lbm3d_preprocess PRIVATE
            ${preprocess_cuda_release_options})
    else ()
        target_link_libraries(lbm3d_preprocess PRIVATE OpenMP::OpenMP_CXX)
    endif ()
    install(TARGETS lbm3d_preprocess
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif ()
