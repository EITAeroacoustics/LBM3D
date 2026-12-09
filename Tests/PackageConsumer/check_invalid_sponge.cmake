execute_process(
    COMMAND "${TEST_MPIEXEC}" -n 2 "${TEST_BINARY}" "${TEST_OPTION}"
    TIMEOUT 20
    RESULT_VARIABLE result
    OUTPUT_VARIABLE output
    ERROR_VARIABLE error)

if (result STREQUAL "0" OR result MATCHES "timeout" OR
    NOT "${output}${error}" MATCHES "${EXPECTED_ERROR}")
    message(FATAL_ERROR
        "Invalid sponge input was not rejected: ${result}\n${output}${error}")
endif ()
