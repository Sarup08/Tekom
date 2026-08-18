# Testing Configuration for tekom
# Sets up testing infrastructure

option(ENABLE_TESTS "Enable test building" ON)

if(ENABLE_TESTS)
    enable_testing()

    # Google Test (optional, for advanced testing)
    option(USE_GOOGLETEST "Use Google Test framework" OFF)
    if(USE_GOOGLETEST)
        find_package(GTest REQUIRED)
        include_directories(${GTEST_INCLUDE_DIRS})
    endif()

    # Test data directory
    set(TEST_DATA_DIR "${CMAKE_SOURCE_DIR}/tests/test_data" CACHE PATH "Test data directory")
endif()
