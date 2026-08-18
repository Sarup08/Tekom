# Metal Configuration for tekom
# Handles Apple Metal framework detection and setup

option(ENABLE_METAL "Enable Metal backend compilation" ${APPLE})

if(ENABLE_METAL AND APPLE)
    find_library(METAL_FRAMEWORK Metal)
    find_library(MPS_FRAMEWORK MetalPerformanceShaders)
    find_library(FOUNDATION_FRAMEWORK Foundation)

    if(METAL_FRAMEWORK AND MPS_FRAMEWORK AND FOUNDATION_FRAMEWORK)
        message(STATUS "Metal framework configured natively.")
        set(HAVE_METAL TRUE)
        add_definitions(-DHAVE_METAL)
    else()
        message(WARNING "Metal frameworks missing. Falling back to CPU.")
        set(ENABLE_METAL OFF)
    endif()
else()
    message(STATUS "Metal not available on this platform.")
endif()
