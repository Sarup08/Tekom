cmake_minimum_required(VERSION 3.18)
project(mlx_engine VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Global compiler warnings for clean code hygiene
add_compile_options(-Wall -Wextra -Wpedantic)

# Include directories
include_directories(include)

# 1. Base Core Sources (Platform & Hardware Agnostic)
set(MLX_ENGINE_SOURCES
    src/backend/cpu_allocator.cpp
    src/backend/cpu_backend.cpp
    src/core/gradient_tape.cpp
    src/core/quantization.cpp
    src/core/log.cpp
    src/core/memory_planner.cpp
    src/core/observability.mm
    src/ir/onnx_parser.cpp
    src/ir/ir_executor.cpp
    src/ir/gguf_parser.cpp
    src/ir/safetensors_parser.cpp
    src/ir/model_loader.cpp
    src/ir/hf_cache_resolver.cpp
    src/llama/llama_model.cpp
    src/llama/llama_context.cpp
    src/llm/transformer_executor.cpp
    src/llm/layer_scheduler.cpp
    src/llm/cuda_layer_scheduler.cpp
    src/llm/metal_layer_scheduler_factory.mm
    src/llm/weight_dispatcher.cpp
    src/server/server.cpp
    src/server/web_ui.cpp
    # Tokenizer pipeline (Phase 3-8)
    src/tokenizer/utf8.cpp
    src/tokenizer/normalizer.cpp
    src/tokenizer/pretokenizer.cpp
    src/tokenizer/bpe_tokenizer.cpp
    src/tokenizer/wordpiece_tokenizer.cpp
    src/tokenizer/unigram_tokenizer.cpp
    src/tokenizer/tokenizer.cpp
)

# Shared definitions and link target storage lists
set(MLX_ENGINE_LIBS)
set(MLX_ENGINE_DEFS)

# 2. Apple Metal Framework Conditional Append
option(ENABLE_METAL "Enable Metal backend compilation" ${APPLE})
if(ENABLE_METAL)
    if(APPLE)
        find_library(METAL_FRAMEWORK Metal)
        find_library(MPS_FRAMEWORK MetalPerformanceShaders)

        if(METAL_FRAMEWORK AND MPS_FRAMEWORK)
            find_library(FOUNDATION_FRAMEWORK Foundation)
            list(APPEND MLX_ENGINE_SOURCES src/backend/metal_backend.mm)
            list(APPEND MLX_ENGINE_SOURCES src/llm/metal_layer_scheduler.mm)
            list(APPEND MLX_ENGINE_SOURCES src/llm/metal_layer_scheduler_factory.mm)
            list(APPEND MLX_ENGINE_LIBS ${METAL_FRAMEWORK} ${MPS_FRAMEWORK} ${FOUNDATION_FRAMEWORK} objc)
            list(APPEND MLX_ENGINE_DEFS HAVE_METAL=1)

            # Note: Metal shader compilation (.metal -> .air) requires the Metal toolchain.
            # For Phase 2, MSL kernels are kept in src/backend/kernels/metal_kernels.metal
            # as reference. Full shader dispatch integration is a Phase 3 task.
            # To enable: install Xcode command line tools and uncomment the custom_command below.
            #
            # set(METAL_KERNEL_SOURCES
            #     ${CMAKE_CURRENT_SOURCE_DIR}/src/backend/kernels/metal_kernels.metal
            # )
            # set(METAL_KERNEL_AIR_FILES)
            # foreach(metal_src ${METAL_KERNEL_SOURCES})
            #     get_filename_component(metal_name ${metal_src} NAME_WE)
            #     set(air_file ${CMAKE_CURRENT_BINARY_DIR}/${metal_name}.air)
            #     add_custom_command(
            #         OUTPUT ${air_file}
            #         COMMAND metal -c -o ${air_file} ${metal_src}
            #         DEPENDS ${metal_src}
            #         COMMENT "Compiling Metal shader: ${metal_src}"
            #     )
            #     list(APPEND METAL_KERNEL_AIR_FILES ${air_file})
            # endforeach()
            # add_library(metal_kernels STATIC ${METAL_KERNEL_AIR_FILES})
            # target_link_libraries(metal_kernels PRIVATE ${METAL_FRAMEWORK})

            message(STATUS "Metal framework configured natively.")
        else()
            message(WARNING "Metal frameworks missing. Falling back entirely to CPU.")
        endif()
    else()
        message(WARNING "ENABLE_METAL is set but Metal is only available on Apple platforms.")
    endif()
endif()

# 3. NVIDIA CUDA Conditional Append
option(ENABLE_CUDA "Enable CUDA backend compilation" OFF)
# Always compile cuda_backend.cpp — it contains stubs for non-CUDA builds.
list(APPEND MLX_ENGINE_SOURCES src/backend/cuda_backend.cpp)
if(ENABLE_CUDA)
    find_package(CUDAToolkit)
    if(CUDAToolkit_FOUND)
        list(APPEND MLX_ENGINE_SOURCES src/backend/kernels/cuda_kernels.cu)
        list(APPEND MLX_ENGINE_LIBS ${CUDAToolkit::cudart})
        list(APPEND MLX_ENGINE_DEFS HAVE_CUDA=1)
        target_include_directories(mlx_engine PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
        set_source_files_properties(src/backend/kernels/cuda_kernels.cu PROPERTIES LANGUAGE CUDA)
        message(STATUS "CUDA backend enabled successfully: ${CUDAToolkit_VERSION}")
    else()
        message(WARNING "CUDA toolkit not found. Defaulting to CPU.")
    endif()
endif()

# 4. Final Unified Static Library Construction
add_library(mlx_engine STATIC ${MLX_ENGINE_SOURCES})
target_link_libraries(mlx_engine PRIVATE ${MLX_ENGINE_LIBS})
target_compile_definitions(mlx_engine PRIVATE ${MLX_ENGINE_DEFS})

# 5. Executables and Test Implementations
add_executable(mlx_demo main.cpp)
target_link_libraries(mlx_demo PRIVATE mlx_engine)

add_executable(demo_phase7 src/demo_phase7.cpp)
target_link_libraries(demo_phase7 PRIVATE mlx_engine)

add_executable(demo_phase8 src/demo_phase8.cpp)
target_link_libraries(demo_phase8 PRIVATE mlx_engine)

add_executable(demo_phase9 src/demo_phase9.cpp)
target_link_libraries(demo_phase9 PRIVATE mlx_engine)

add_executable(demo_phase10 src/demo_phase10.cpp)
target_link_libraries(demo_phase10 PRIVATE mlx_engine)

add_executable(demo_gpu_transformer src/demo_gpu_transformer.cpp)
target_link_libraries(demo_gpu_transformer PRIVATE mlx_engine)

add_executable(test_gguf_parser src/test_gguf_parser.cpp)
target_link_libraries(test_gguf_parser PRIVATE mlx_engine)

add_executable(aief_server src/server/main_server.cpp)
target_link_libraries(aief_server PRIVATE mlx_engine)

# Tokenizer tests and demos
add_executable(test_tokenizer src/test_tokenizer.cpp)
target_link_libraries(test_tokenizer PRIVATE mlx_engine)

add_executable(test_unigram src/test_unigram.cpp)
target_link_libraries(test_unigram PRIVATE mlx_engine)

add_executable(test_transformer_executor src/test_transformer_executor.cpp)
target_link_libraries(test_transformer_executor PRIVATE mlx_engine)

add_executable(test_tokenizers src/test_tokenizers.cpp)
target_link_libraries(test_tokenizers PRIVATE mlx_engine)

# Profiling test (optional, uncomment to build)
# add_executable(test_profiling src/test_profiling.cpp)
# target_link_libraries(test_profiling PRIVATE mlx_engine)
