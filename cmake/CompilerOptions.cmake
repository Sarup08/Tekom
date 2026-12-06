# Compiler Options for tekom
# Provides consistent compiler flags across platforms

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|AppleClang|GNU")
    # Base warnings
    add_compile_options(
        -Wall
        -Wextra
        -Wpedantic
        -Wconversion
        -Wsign-conversion
        -Wnull-dereference
        -Wdouble-promotion
        -Wformat=2
    )

    # C++17 features
    add_compile_options(-std=c++17)

    # Debug flags
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        # No -DDEBUG: no code consumes it, and the macro collides with
        # log.h's LogLevel::DEBUG enum member (Debug builds failed to
        # compile — "error: expected identifier" — until 2026-12-06).
        add_compile_options(-g -O0)
    elseif(CMAKE_BUILD_TYPE STREQUAL "Release")
        add_compile_options(-O3 -DNDEBUG)
    elseif(CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo")
        add_compile_options(-O2 -g -DNDEBUG)
    endif()

elseif(MSVC)
    # MSVC warnings
    add_compile_options(
        /W4
        /permissive-
    )

    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        add_compile_options(/Od /Zi)  # no /DDEBUG — collides with LogLevel::DEBUG (see above)
    elseif(CMAKE_BUILD_TYPE STREQUAL "Release")
        add_compile_options(/O2 /DNDEBUG)
    endif()
endif()
