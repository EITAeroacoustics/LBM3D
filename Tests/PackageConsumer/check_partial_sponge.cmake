execute_process(
    COMMAND "${TEST_MPIEXEC}" -n 2 "${TEST_BINARY}"
        test.rank_zero_sponge_only=1
    TIMEOUT 20
    RESULT_VARIABLE result
    OUTPUT_VARIABLE output
    ERROR_VARIABLE error)

if (result STREQUAL "0" OR result MATCHES "timeout" OR
    NOT "${output}${error}" MATCHES
        "CaseDefinition.sponge_strength must be present on every MPI rank")
    message(FATAL_ERROR
        "Partial sponge input was not rejected collectively: ${result}\n${output}${error}")
endif ()
