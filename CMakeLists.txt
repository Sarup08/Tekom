cmake_minimum_required(VERSION 3.18)
project(tekom VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Output directory organization
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# Include cmake modules
list(APPEND CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake")

# Include compiler options
include(CompilerOptions)

# Include warnings
include(Warnings)

# Global compiler warnings for clean code hygiene
add_compile_options(-Wall -Wextra -Wpedantic)

# Include directories
include_directories(include)

# ============================================================
# Core Library
# ============================================================
add_library(tekom_core STATIC
    src/core/batching.cpp
    src/core/gradient_tape.cpp
    src/core/log.cpp
    src/core/memory_planner.cpp
    src/core/observability.mm
    src/core/quantization.cpp
)

# ============================================================
# Backend Library
# ============================================================
set(TEKOM_BACKEND_SOURCES
    src/backend/cpu/cpu_allocator.cpp
    src/backend/cpu/cpu_backend.cpp
    src/backend/cuda/cuda_backend.cpp
    src/backend/gpu_backend.cpp
)

# Apple Metal
option(ENABLE_METAL "Enable Metal backend compilation" ${APPLE})
if(ENABLE_METAL)
    if(APPLE)
        find_library(METAL_FRAMEWORK Metal)
        find_library(MPS_FRAMEWORK MetalPerformanceShaders)

        if(METAL_FRAMEWORK AND MPS_FRAMEWORK)
            find_library(FOUNDATION_FRAMEWORK Foundation)
            list(APPEND TEKOM_BACKEND_SOURCES src/backend/metal/metal_backend.mm)
            list(APPEND TEKOM_LIBS ${METAL_FRAMEWORK} ${MPS_FRAMEWORK} ${FOUNDATION_FRAMEWORK} objc)
            list(APPEND TEKOM_DEFS HAVE_METAL=1)
            message(STATUS "Metal framework configured natively.")
        else()
            message(WARNING "Metal frameworks missing. Falling back entirely to CPU.")
        endif()
    else()
        message(WARNING "ENABLE_METAL is set but Metal is only available on Apple platforms.")
    endif()
endif()

# NVIDIA CUDA
option(ENABLE_CUDA "Enable CUDA backend compilation" OFF)
if(ENABLE_CUDA)
    find_package(CUDAToolkit)
    if(CUDAToolkit_FOUND)
        list(APPEND TEKOM_BACKEND_SOURCES src/backend/cuda/cuda_kernels.cu)
        list(APPEND TEKOM_LIBS ${CUDAToolkit::cudart})
        list(APPEND TEKOM_DEFS HAVE_CUDA=1)
        target_include_directories(tekom PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
        set_source_files_properties(src/backend/cuda/cuda_kernels.cu PROPERTIES LANGUAGE CUDA)
        message(STATUS "CUDA backend enabled successfully: ${CUDAToolkit_VERSION}")
    else()
        message(WARNING "CUDA toolkit not found. Defaulting to CPU.")
    endif()
endif()

add_library(tekom_backend STATIC ${TEKOM_BACKEND_SOURCES})
target_link_libraries(tekom_backend PRIVATE tekom_core ${TEKOM_LIBS})
target_compile_definitions(tekom_backend PRIVATE ${TEKOM_DEFS})

# ============================================================
# IR Library
# ============================================================
add_library(tekom_ir STATIC
    src/ir/onnx_parser.cpp
    src/ir/ir_executor.cpp
    src/ir/gguf_parser.cpp
    src/ir/safetensors_parser.cpp
    src/ir/model_loader.cpp
    src/ir/hf_cache_resolver.cpp
)
target_link_libraries(tekom_ir PRIVATE tekom_core tekom_backend)

# ============================================================
# Model Library
# ============================================================
add_library(tekom_model STATIC
    src/model/llama_model.cpp
    src/model/llama_context.cpp
)
target_link_libraries(tekom_model PRIVATE tekom_ir tekom_backend tekom_core)

# ============================================================
# Tokenizer Library
# ============================================================
add_library(tekom_tokenizer STATIC
    src/tokenizer/utf8.cpp
    src/tokenizer/normalizer.cpp
    src/tokenizer/pretokenizer.cpp
    src/tokenizer/bpe_tokenizer.cpp
    src/tokenizer/wordpiece_tokenizer.cpp
    src/tokenizer/unigram_tokenizer.cpp
    src/tokenizer/tokenizer.cpp
)
target_link_libraries(tekom_tokenizer PRIVATE tekom_core)

# ============================================================
# Runtime Library
# ============================================================
set(TEKOM_RUNTIME_SOURCES
    src/runtime/transformer_executor.cpp
    src/runtime/layer_scheduler.cpp
    src/runtime/weight_dispatcher.cpp
)

if(ENABLE_METAL AND APPLE)
    list(APPEND TEKOM_RUNTIME_SOURCES
        src/runtime/metal_layer_scheduler.mm
        src/runtime/metal_layer_scheduler_factory.mm
    )
endif()

add_library(tekom_runtime STATIC ${TEKOM_RUNTIME_SOURCES})
target_link_libraries(tekom_runtime PRIVATE tekom_core tekom_backend tekom_model tekom_tokenizer)

# ============================================================
# Server Library
# ============================================================
add_library(tekom_server STATIC
    src/server/server.cpp
    src/server/web_ui.cpp
    src/server/main_server.cpp
)
target_link_libraries(tekom_server PRIVATE tekom_runtime)

# ============================================================
# Utilities Library
# ============================================================
add_library(tekom_util STATIC
    src/util/util.cpp
)

# ============================================================
# Main Library (unified)
# ============================================================
add_library(tekom STATIC
    src/core/batching.cpp
    src/core/gradient_tape.cpp
    src/core/log.cpp
    src/core/memory_planner.cpp
    src/core/observability.mm
    src/core/quantization.cpp
    src/backend/cpu/cpu_allocator.cpp
    src/backend/cpu/cpu_backend.cpp
    src/backend/cuda/cuda_backend.cpp
    src/backend/gpu_backend.cpp
    src/backend/metal/metal_backend.mm
    src/ir/onnx_parser.cpp
    src/ir/ir_executor.cpp
    src/ir/gguf_parser.cpp
    src/ir/safetensors_parser.cpp
    src/ir/model_loader.cpp
    src/ir/hf_cache_resolver.cpp
    src/model/llama_model.cpp
    src/model/llama_context.cpp
    src/runtime/transformer_executor.cpp
    src/runtime/layer_scheduler.cpp
    src/runtime/metal_layer_scheduler.mm
    src/runtime/metal_layer_scheduler_factory.mm
    src/runtime/weight_dispatcher.cpp
    src/server/server.cpp
    src/server/web_ui.cpp
    src/server/main_server.cpp
    src/tokenizer/utf8.cpp
    src/tokenizer/normalizer.cpp
    src/tokenizer/pretokenizer.cpp
    src/tokenizer/bpe_tokenizer.cpp
    src/tokenizer/wordpiece_tokenizer.cpp
    src/tokenizer/unigram_tokenizer.cpp
    src/tokenizer/tokenizer.cpp
    src/util/util.cpp
)
target_link_libraries(tekom PRIVATE ${TEKOM_LIBS})
target_compile_definitions(tekom PUBLIC ${TEKOM_DEFS})

# ============================================================
# Examples
# ============================================================
set(EXAMPLE_OUTPUT_DIR ${CMAKE_BINARY_DIR}/examples)

add_executable(hello_tensor examples/hello_tensor/main.cpp)
target_link_libraries(hello_tensor PRIVATE tekom)
set_target_properties(hello_tensor PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${EXAMPLE_OUTPUT_DIR})

add_executable(tokenize examples/tokenize/main.cpp)
target_link_libraries(tokenize PRIVATE tekom)
set_target_properties(tokenize PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${EXAMPLE_OUTPUT_DIR})

add_executable(load_model examples/load_model/main.cpp)
target_link_libraries(load_model PRIVATE tekom)
set_target_properties(load_model PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${EXAMPLE_OUTPUT_DIR})

add_executable(chat_completion examples/chat_completion/main.cpp)
target_link_libraries(chat_completion PRIVATE tekom)
set_target_properties(chat_completion PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${EXAMPLE_OUTPUT_DIR})

add_executable(streaming examples/streaming/main.cpp)
target_link_libraries(streaming PRIVATE tekom)
set_target_properties(streaming PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${EXAMPLE_OUTPUT_DIR})

add_executable(custom_backend examples/custom_backend/main.cpp)
target_link_libraries(custom_backend PRIVATE tekom)
set_target_properties(custom_backend PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${EXAMPLE_OUTPUT_DIR})

# ============================================================
# Tests
# ============================================================
enable_testing()

set(TEST_OUTPUT_DIR ${CMAKE_BINARY_DIR}/tests)

# Core tests
add_executable(test_simple tests/core/test_simple.cpp)
target_link_libraries(test_simple PRIVATE tekom)
add_test(NAME test_simple COMMAND test_simple)
set_target_properties(test_simple PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${TEST_OUTPUT_DIR})

add_executable(test_bool tests/core/test_bool.cpp)
target_link_libraries(test_bool PRIVATE tekom)
add_test(NAME test_bool COMMAND test_bool)
set_target_properties(test_bool PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${TEST_OUTPUT_DIR})

add_executable(test_str tests/core/test_str.cpp)
target_link_libraries(test_str PRIVATE tekom)
add_test(NAME test_str COMMAND test_str)
set_target_properties(test_str PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${TEST_OUTPUT_DIR})

add_executable(test_trunc tests/core/test_trunc.cpp)
target_link_libraries(test_trunc PRIVATE tekom)
add_test(NAME test_trunc COMMAND test_trunc)
set_target_properties(test_trunc PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${TEST_OUTPUT_DIR})

add_executable(test_utf8 tests/core/test_utf8.cpp)
target_link_libraries(test_utf8 PRIVATE tekom)
add_test(NAME test_utf8 COMMAND test_utf8)
set_target_properties(test_utf8 PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${TEST_OUTPUT_DIR})

# Parser tests
add_executable(test_json_parser tests/parser/test_json_parser.cpp)
target_link_libraries(test_json_parser PRIVATE tekom)
add_test(NAME test_json_parser COMMAND test_json_parser)
set_target_properties(test_json_parser PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${TEST_OUTPUT_DIR})

add_executable(test_gguf_parser tests/parser/test_gguf_parser.cpp)
target_link_libraries(test_gguf_parser PRIVATE tekom)
add_test(NAME test_gguf_parser COMMAND test_gguf_parser)
set_target_properties(test_gguf_parser PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${TEST_OUTPUT_DIR})

add_executable(test_gguf_debug tests/parser/test_gguf_debug.cpp)
target_link_libraries(test_gguf_debug PRIVATE tekom)
# test_gguf_debug requires an arg; skip it in CTest (run manually: ./test_gguf_debug 1)
set_target_properties(test_gguf_debug PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${TEST_OUTPUT_DIR})

add_executable(test_gguf_min tests/parser/test_gguf_min.cpp)
target_link_libraries(test_gguf_min PRIVATE tekom)
add_test(NAME test_gguf_min COMMAND test_gguf_min)
set_target_properties(test_gguf_min PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${TEST_OUTPUT_DIR})

add_executable(test_gguf_simple tests/parser/test_gguf_simple.cpp)
target_link_libraries(test_gguf_simple PRIVATE tekom)
add_test(NAME test_gguf_simple COMMAND test_gguf_simple)
set_target_properties(test_gguf_simple PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${TEST_OUTPUT_DIR})

add_executable(test_gguf_stderr tests/parser/test_gguf_stderr.cpp)
target_link_libraries(test_gguf_stderr PRIVATE tekom)
add_test(NAME test_gguf_stderr COMMAND test_gguf_stderr)
set_target_properties(test_gguf_stderr PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${TEST_OUTPUT_DIR})

# Tokenizer tests
add_executable(test_tokenizer tests/tokenizer/test_tokenizer.cpp)
target_link_libraries(test_tokenizer PRIVATE tekom)
add_test(NAME test_tokenizer COMMAND test_tokenizer)
set_target_properties(test_tokenizer PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${TEST_OUTPUT_DIR})

add_executable(test_unigram tests/tokenizer/test_unigram.cpp)
target_link_libraries(test_unigram PRIVATE tekom)
add_test(NAME test_unigram COMMAND test_unigram)
set_target_properties(test_unigram PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${TEST_OUTPUT_DIR})

add_executable(test_tokenizers tests/tokenizer/test_tokenizers.cpp)
target_link_libraries(test_tokenizers PRIVATE tekom)
add_test(NAME test_tokenizers COMMAND test_tokenizers)
set_target_properties(test_tokenizers PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${TEST_OUTPUT_DIR})

add_executable(test_normalizer_pretokenizer tests/tokenizer/test_normalizer_pretokenizer.cpp)
target_link_libraries(test_normalizer_pretokenizer PRIVATE tekom)
add_test(NAME test_normalizer_pretokenizer COMMAND test_normalizer_pretokenizer)
set_target_properties(test_normalizer_pretokenizer PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${TEST_OUTPUT_DIR})

# Runtime tests
add_executable(test_transformer_executor tests/runtime/test_transformer_executor.cpp)
target_link_libraries(test_transformer_executor PRIVATE tekom)
add_test(NAME test_transformer_executor COMMAND test_transformer_executor)
set_target_properties(test_transformer_executor PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${TEST_OUTPUT_DIR})

add_executable(test_rms_norm_with_weights tests/runtime/test_rms_norm_with_weights.cpp)
target_link_libraries(test_rms_norm_with_weights PRIVATE tekom)
add_test(NAME test_rms_norm_with_weights COMMAND test_rms_norm_with_weights)
set_target_properties(test_rms_norm_with_weights PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${TEST_OUTPUT_DIR})

add_executable(test_rope_asan tests/runtime/test_rope_asan.cpp)
target_link_libraries(test_rope_asan PRIVATE tekom)
add_test(NAME test_rope_asan COMMAND test_rope_asan)
set_target_properties(test_rope_asan PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${TEST_OUTPUT_DIR})

add_executable(test_gpu_validation tests/runtime/test_gpu_validation.cpp)
target_link_libraries(test_gpu_validation PRIVATE tekom)
add_test(NAME test_gpu_validation COMMAND test_gpu_validation)
set_target_properties(test_gpu_validation PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${TEST_OUTPUT_DIR})

# Integration tests
add_executable(test_real_model tests/integration/test_real_model.cpp)
target_link_libraries(test_real_model PRIVATE tekom)
# test_real_model requires a GGUF file arg; skip it in CTest (run manually)
set_target_properties(test_real_model PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${TEST_OUTPUT_DIR})
