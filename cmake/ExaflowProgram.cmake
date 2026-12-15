# Keep the LBM3D build targets and developer API independent of product names.
# A relative link lets existing batch scripts use the same binary after relocation.
function(exaflow_install_program target program destination component)
    set_target_properties(${target} PROPERTIES OUTPUT_NAME "${program}")
    install(TARGETS ${target} RUNTIME DESTINATION "${destination}" COMPONENT "${component}")

    set(legacy "$<TARGET_FILE_DIR:${target}>/${target}")
    add_custom_command(TARGET ${target} POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E create_symlink "$<TARGET_FILE_NAME:${target}>" "${legacy}"
        VERBATIM)
    install(PROGRAMS "${legacy}" DESTINATION "${destination}" COMPONENT "${component}")
endfunction()
