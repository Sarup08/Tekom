cmake_minimum_required(VERSION 3.18)
project(tekom VERSION 0.1.0 LANGUAGES CXX OBJCXX)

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

# Include packaging (CPack; gated on -DENABLE_PACKAGING=ON, ADR 0023)
include(Packaging)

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
    src/core/quant_block.cpp
    src/core/turbo_quant.cpp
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
            # metal_backend.mm split (QSA task #9): shader sources + the kernel
            # registry, and the dispatch methods by concern. All are .mm and all
            # need ARC (see the note below).
            list(APPEND TEKOM_BACKEND_SOURCES
                src/backend/metal/metal_backend.mm
                src/backend/metal/metal_shaders.mm
                src/backend/metal/metal_dispatch_attn.mm
                src/backend/metal/metal_dispatch_ops.mm
                src/backend/metal/metal_dispatch_gemv.mm)
            # ARC: every dispatch function allocates its per-call MTLBuffers as
            # locals. Without ARC those are never released — a prefill leaked
            # several GiB of GPU buffers (watched: IOAccelerator grew to 5.7G).
            # The void* pipeline_cache_ entries are managed explicitly via
            # __bridge_retained (compile_pipeline) / __bridge_transfer (dtor).
            foreach(_metal_src metal_backend metal_shaders metal_dispatch_attn metal_dispatch_ops metal_dispatch_gemv)
                set_source_files_properties(src/backend/metal/${_metal_src}.mm
                    PROPERTIES COMPILE_FLAGS "-fobjc-arc")
            endforeach()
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
    src/model/model_graph_builder.cpp
    src/vision/vision.cpp
    src/vision/image_decode.cpp
    src/vision/pdf_decode.cpp
)
target_link_libraries(tekom_model PRIVATE tekom_ir tekom_backend tekom_core tekom_grammar tekom_util)

# ============================================================
# Tokenizer Library
# ============================================================
add_library(tekom_tokenizer STATIC
    src/tokenizer/utf8.cpp
    src/tokenizer/normalizer.cpp
    src/tokenizer/pretokenizer.cpp
    src/tokenizer/unicode_classes.cpp
    src/tokenizer/unicode_normalization.cpp
    src/tokenizer/unicode_lowercases.cpp
    src/tokenizer/regex_split.cpp
    src/tokenizer/bpe_tokenizer.cpp
    src/tokenizer/wordpiece_tokenizer.cpp
    src/tokenizer/unigram_tokenizer.cpp
    src/tokenizer/sentencepiece.cpp
    src/tokenizer/chat_template.cpp
    src/tokenizer/unigram_viterbi.cpp
    src/tokenizer/tokenizer.cpp
)
target_link_libraries(tekom_tokenizer PRIVATE tekom_core)

# ============================================================
# Grammar Library (GBNF constrained decoding)
# ============================================================
add_library(tekom_grammar STATIC
    src/grammar/gbnf.cpp
)
target_link_libraries(tekom_grammar PRIVATE tekom_tokenizer)

# ============================================================
# Runtime Library
# ============================================================
set(TEKOM_RUNTIME_SOURCES
    src/runtime/transformer_executor.cpp
    src/runtime/executor_attention.cpp
    src/runtime/kpool_cache.cpp
    src/runtime/qsa_selection.cpp
    src/runtime/speculative_decode.cpp
    src/runtime/executor_dflash2.cpp
    src/runtime/executor_recurrent.cpp
    src/runtime/executor_qwen4.cpp
    src/runtime/executor_inkling.cpp
    src/runtime/executor_ffn.cpp
    src/runtime/executor_common.cpp
    src/runtime/executor_embeddings.cpp
    src/runtime/executor_gemma4.cpp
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
    src/util/inflate.cpp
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
    src/core/quant_block.cpp
    src/core/turbo_quant.cpp
    src/backend/cpu/cpu_allocator.cpp
    src/backend/cpu/cpu_backend.cpp
    src/backend/cuda/cuda_backend.cpp
    src/backend/gpu_backend.cpp
    src/backend/metal/metal_backend.mm
    src/backend/metal/metal_shaders.mm
    src/backend/metal/metal_dispatch_attn.mm
    src/backend/metal/metal_dispatch_ops.mm
    src/backend/metal/metal_dispatch_gemv.mm
    src/ir/onnx_parser.cpp
    src/ir/ir_executor.cpp
    src/ir/gguf_parser.cpp
    src/ir/safetensors_parser.cpp
    src/ir/model_loader.cpp
    src/ir/hf_cache_resolver.cpp
    src/model/llama_model.cpp
    src/model/llama_context.cpp
    src/model/model_graph_builder.cpp
    src/vision/vision.cpp
    src/vision/image_decode.cpp
    src/vision/pdf_decode.cpp
    src/runtime/transformer_executor.cpp
    src/runtime/executor_attention.cpp
    src/runtime/kpool_cache.cpp
    src/runtime/qsa_selection.cpp
    src/runtime/speculative_decode.cpp
    src/runtime/executor_dflash2.cpp
    src/runtime/executor_recurrent.cpp
    src/runtime/executor_qwen4.cpp
    src/runtime/executor_inkling.cpp
    src/runtime/executor_ffn.cpp
    src/runtime/executor_common.cpp
    src/runtime/executor_embeddings.cpp
    src/runtime/executor_gemma4.cpp
    src/runtime/layer_scheduler.cpp
    src/runtime/metal_layer_scheduler.mm
    src/runtime/metal_layer_scheduler_factory.mm
    src/runtime/weight_dispatcher.cpp
    src/grammar/gbnf.cpp
    src/server/server.cpp
    src/server/web_ui.cpp
    src/server/main_server.cpp
    src/tokenizer/utf8.cpp
    src/tokenizer/normalizer.cpp
    src/tokenizer/pretokenizer.cpp
    src/tokenizer/unicode_classes.cpp
    src/tokenizer/unicode_normalization.cpp
    src/tokenizer/unicode_lowercases.cpp
    src/tokenizer/regex_split.cpp
    src/tokenizer/bpe_tokenizer.cpp
    src/tokenizer/wordpiece_tokenizer.cpp
    src/tokenizer/unigram_tokenizer.cpp
    src/tokenizer/sentencepiece.cpp
    src/tokenizer/chat_template.cpp
    src/tokenizer/unigram_viterbi.cpp
    src/tokenizer/tokenizer.cpp
    src/util/util.cpp
    src/util/inflate.cpp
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
# AIEF Engine Server (runnable)
# ============================================================
# The only path that loads a real model and serves the API. main_server.cpp's
# main() is also compiled into the tekom/tekom_server static libs, but a static
# lib never links itself into a binary — without this target there is no
# buildable server. (The lib's main_server.o is not pulled here: its symbols are
# already defined by the executable's own copy, so there is no duplicate.)
add_executable(run_server src/server/main_server.cpp)
target_link_libraries(run_server PRIVATE tekom)
set_target_properties(run_server PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# ============================================================
# Install (ADR 0023) — makes the engine installable/runnable:
# `cmake --install build --prefix <dir>` places the server binary,
# the unified static lib, and the public headers. Examples stay
# in-repo (dev tools, run from the build tree); the sub-libraries
# (tekom_core etc.) are NOT installed — the unified `tekom` target
# is self-contained, and eight archives would only make users
# guess which to link.
# ============================================================
include(GNUInstallDirs)
install(TARGETS run_server
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(TARGETS tekom
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/tekom
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        PATTERN ".DS_Store" EXCLUDE)
# Apache-2.0 §4: a distributed binary must carry the license — CPack's
# TGZ/ZIP do NOT auto-embed CPACK_RESOURCE_FILE_LICENSE (that is DEB/RPM/
# NSIS metadata), so install it (and the README) into the tree.
install(FILES LICENSE README.md DESTINATION ${CMAKE_INSTALL_DOCDIR})

# ============================================================
# Tests
# ============================================================
enable_testing()

set(TEST_OUTPUT_DIR ${CMAKE_BINARY_DIR}/tests)

# One executable per test file (glob+loop), named <subdir>_<basename> so the 10
# basenames duplicated across dirs stay unique. Each file keeps its own TEST_MAIN(),
# so each binary is self-contained and isolated for crash/leak/ASan. Replaces the
# ~153 lines of per-test boilerplate above.
foreach(subdir backend core integration model parser runtime server tokenizer vision)
    file(GLOB _files
        tests/${subdir}/test_*.cpp
        tests/${subdir}/test_*.mm)
    foreach(f ${_files})
        get_filename_component(_name ${f} NAME_WE)
        add_executable(${subdir}_${_name} ${f})
        target_link_libraries(${subdir}_${_name} PRIVATE tekom)
        if(subdir STREQUAL "server")
            target_link_libraries(${subdir}_${_name} PRIVATE tekom_server)
        endif()
        if("${f}" MATCHES "\\.mm$")
            target_link_libraries(${subdir}_${_name} PRIVATE "-framework Metal" "-framework Foundation")
        endif()
        if((subdir STREQUAL "runtime" OR subdir STREQUAL "tokenizer"
             OR "${_name}" MATCHES "asan")
           AND NOT CMAKE_CXX_FLAGS MATCHES "thread")
            # AND NOT thread: the TSan lane configures a global
            # -fsanitize=thread, which clang refuses alongside the baked-in
            # -fsanitize=address below (invalid-argument error).
            target_compile_options(${subdir}_${_name} PRIVATE "-fsanitize=address" "-fno-omit-frame-pointer")
            target_link_options(${subdir}_${_name} PRIVATE "-fsanitize=address" "-fno-omit-frame-pointer")
        endif()
        set_target_properties(${subdir}_${_name} PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${TEST_OUTPUT_DIR})
        if("${_name}" MATCHES "test_real_model")
            continue()
        endif()
        if(CMAKE_CXX_FLAGS MATCHES "thread" AND "${_name}" MATCHES "asan")
            # ASan-dedicated target under the TSan lane: compiled (plain) but
            # not registered — its purpose is covered by the ASan lane.
            continue()
        endif()
        add_test(NAME ${subdir}_${_name} COMMAND ${subdir}_${_name})
    endforeach()
endforeach()

# test_real_model needs a GGUF file arg; intentionally not registered in CTest.
# Manual run: ./tests_integration --real_model <path/to/model.gguf>

# ============================================================
# Benchmarks
# ============================================================
# Benchmarks are buildable but intentionally NOT registered in CTest: they are
# timing measurements, not pass/fail gates, so they must not gate the CI suite.
# Each mirrors the test pattern (link tekom, same include dirs) but adds -O2 so
# the numbers reflect an optimized build regardless of the global build type.
set(BENCH_OUTPUT_DIR ${CMAKE_BINARY_DIR}/benchmarks)

add_executable(bench_gemv benchmarks/bench_gemv.cpp)
target_link_libraries(bench_gemv PRIVATE tekom)
target_compile_options(bench_gemv PRIVATE -O2)
set_target_properties(bench_gemv PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${BENCH_OUTPUT_DIR})

add_executable(bench_tokenize benchmarks/tokenizer/bench_tokenize.cpp)
target_link_libraries(bench_tokenize PRIVATE tekom)
target_compile_options(bench_tokenize PRIVATE -O2)
set_target_properties(bench_tokenize PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${BENCH_OUTPUT_DIR})

add_executable(bench_model benchmarks/bench_model.cpp)
target_link_libraries(bench_model PRIVATE tekom)
target_compile_options(bench_model PRIVATE -O2)
set_target_properties(bench_model PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${BENCH_OUTPUT_DIR})

# `make bench` builds every benchmark executable (DEPENDS) then runs each one.
# Not a CTest entry: benchmarks are timing measurements, not pass/fail gates.
add_custom_target(bench
    COMMAND ${BENCH_OUTPUT_DIR}/bench_gemv
    COMMAND ${BENCH_OUTPUT_DIR}/bench_tokenize
    COMMAND ${BENCH_OUTPUT_DIR}/bench_model
    DEPENDS bench_gemv bench_tokenize bench_model
)
