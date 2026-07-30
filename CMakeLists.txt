cmake_minimum_required(VERSION 3.18)
project(mlx_engine VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ── Include directories ──────────────────────────────────────────
include_directories(include)

# ── Core library ─────────────────────────────────────────────────
add_library(mlx_engine STATIC
    src/backend/cpu_allocator.cpp
    src/backend/cpu_backend.cpp
    src/backend/gpu_backend.cpp
    src/backend/metal_backend.mm
    src/backend/cuda_backend.cpp
    src/backend/kernel_tuner.cpp
    src/core/gradient_tape.cpp
    src/core/quantization.cpp
    src/core/batching.cpp
    src/core/observability.cpp
    src/ir/onnx_parser.cpp
    src/ir/ir_executor.cpp
    src/ir/gguf_parser.cpp
    src/ir/safetensors_parser.cpp
    src/ir/model_loader.cpp
    src/ir/hf_cache_resolver.cpp
    src/llama/llama_model.cpp
    src/llama/llama_context.cpp
    src/server/server.cpp
    src/server/web_ui.cpp
)

# ── Metal framework (Apple only) ─────────────────────────────────
if(APPLE)
    find_library(METAL_FRAMEWORK Metal)
    find_library(MPS_FRAMEWORK MetalPerformanceShaders)

    if(METAL_FRAMEWORK AND MPS_FRAMEWORK)
        target_link_libraries(mlx_engine PRIVATE ${METAL_FRAMEWORK} ${MPS_FRAMEWORK} objc)
        target_compile_definitions(mlx_engine PRIVATE HAVE_METAL=1)
        message(STATUS "Metal framework found: ${METAL_FRAMEWORK}, ${MPS_FRAMEWORK}")
    else()
        message(WARNING "Metal framework not found. Metal backend will not be available.")
    endif()
endif()

# ── CUDA support (optional) ──────────────────────────────────────
option(ENABLE_CUDA "Enable CUDA backend" OFF)

if(ENABLE_CUDA)
    find_package(CUDA)

    if(CUDA_FOUND)
        target_link_libraries(mlx_engine PRIVATE ${CUDA_cudart_LIBRARY} ${CUDA_cublas_LIBRARY})
        target_compile_definitions(mlx_engine PRIVATE HAVE_CUDA=1)

        # Add CUDA source files if nvcc is available
        if(CUDA_NVCC_EXECUTABLE)
            set_source_files_properties(src/backend/cuda_backend.cpp PROPERTIES LANGUAGE CUDA)
            message(STATUS "CUDA found: ${CUDA_VERSION}")
            message(STATUS "CUDA backend enabled")
        else()
            message(WARNING "CUDA toolkit found but nvcc not available. CUDA backend will use CPU fallback.")
        endif()
    else()
        message(WARNING "CUDA not found. CUDA backend will not be available.")
        message(STATUS "To enable CUDA, install CUDA toolkit and run: cmake -DENABLE_CUDA=ON ..")
    endif()
endif()

# ── Demo executable ──────────────────────────────────────────────
add_executable(mlx_demo main.cpp)
target_link_libraries(mlx_demo PRIVATE mlx_engine)

# ── GPU backend demo ─────────────────────────────────────────────
add_executable(demo_phase7 src/demo_phase7.cpp)
target_link_libraries(demo_phase7 PRIVATE mlx_engine)

# ── Phase 8 demo ─────────────────────────────────────────────────
add_executable(demo_phase8 src/demo_phase8.cpp)
target_link_libraries(demo_phase8 PRIVATE mlx_engine)

# ── Phase 9 demo ─────────────────────────────────────────────────
add_executable(demo_phase9 src/demo_phase9.cpp)
target_link_libraries(demo_phase9 PRIVATE mlx_engine)

# ── GGUF parser test ─────────────────────────────────────────────
add_executable(test_gguf_parser src/test_gguf_parser.cpp)
target_link_libraries(test_gguf_parser PRIVATE mlx_engine)
target_compile_options(test_gguf_parser PRIVATE -Wall -Wextra -pedantic)

# ── LLM Server executable ────────────────────────────────────────
add_executable(aief_server src/server/main_server.cpp)
target_link_libraries(aief_server PRIVATE mlx_engine)

# ── Compiler warnings ────────────────────────────────────────────
target_compile_options(mlx_engine PRIVATE -Wall -Wextra -pedantic)
target_compile_options(mlx_demo    PRIVATE -Wall -Wextra -pedantic)
target_compile_options(demo_phase7 PRIVATE -Wall -Wextra -pedantic)
target_compile_options(demo_phase8 PRIVATE -Wall -Wextra -pedantic)
target_compile_options(demo_phase9 PRIVATE -Wall -Wextra -pedantic)
target_compile_options(aief_server PRIVATE -Wall -Wextra -pedantic)
