install(EXPORT LBM3DTargets
    FILE LBM3DTargets.cmake
    NAMESPACE LBM3D::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/LBM3D)
configure_package_config_file(
    cmake/LBM3DConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/LBM3DConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/LBM3D)
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/LBM3DConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMinorVersion)
install(FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/LBM3DBackend.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/LBM3DConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/LBM3DConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/LBM3D)
