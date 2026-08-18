# Version Configuration for tekom
# Handles version management and generation

set(TEKOM_VERSION_MAJOR 0)
set(TEKOM_VERSION_MINOR 1)
set(TEKOM_VERSION_PATCH 0)
set(TEKOM_VERSION "${TEKOM_VERSION_MAJOR}.${TEKOM_VERSION_MINOR}.${TEKOM_VERSION_PATCH}")

# Generate version header
configure_file(
    "${CMAKE_SOURCE_DIR}/cmake/version.h.in"
    "${CMAKE_BINARY_DIR}/tekom/version.h"
    @ONLY
)

# Version target
add_custom_target(version
    COMMAND ${CMAKE_COMMAND} -E echo "Tekom version: ${TEKOM_VERSION}"
    COMMENT "Displaying tekom version"
)
