# CUDA Configuration for tekom
# Handles NVIDIA CUDA toolkit detection and setup

option(ENABLE_CUDA "Enable CUDA backend compilation" OFF)

if(ENABLE_CUDA)
    find_package(CUDAToolkit REQUIRED)

    if(CUDAToolkit_FOUND)
        message(STATUS "CUDA toolkit found: ${CUDAToolkit_VERSION}")

        # Enable CUDA language
        enable_language(CUDA)

        # CUDA flags
        set(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} -std=c++17")
        set(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} -O3")

        # Add CUDA definitions
        add_definitions(-DHAVE_CUDA)

        message(STATUS "CUDA backend enabled successfully")
    else()
        message(WARNING "CUDA toolkit not found. Disabling CUDA backend.")
        set(ENABLE_CUDA OFF)
    endif()
endif()
