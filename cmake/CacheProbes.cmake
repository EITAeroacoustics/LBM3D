# Optional CMAKE_PROJECT_LBM3D_INCLUDE, evaluated after project() has
# initialized the parent C/C++ compilers. Only nested projects (including
# FindMPI try_compile) inherit these launcher defaults. Keep user overrides.
find_program(_lbm_probe_cache NAMES ccache NO_CACHE)
if (_lbm_probe_cache)
    foreach(_lang IN ITEMS C CXX)
        if (NOT DEFINED CMAKE_${_lang}_COMPILER_LAUNCHER
                AND NOT DEFINED ENV{CMAKE_${_lang}_COMPILER_LAUNCHER})
            set(ENV{CMAKE_${_lang}_COMPILER_LAUNCHER} "${_lbm_probe_cache}")
        endif ()
    endforeach ()
    unset(_lang)
else ()
    message(STATUS "ccache unavailable, using uncached configuration probes")
endif ()
unset(_lbm_probe_cache)
