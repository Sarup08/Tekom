# Warning Configuration for tekom
# Provides consistent warning settings

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|AppleClang|GNU")
    # Extra warnings
    add_compile_options(
        -Wno-unused-parameter
        -Wno-unused-variable
        -Wno-unused-function
    )

    # Warning as error in CI
    if(TEKOM_WARNINGS_AS_ERRORS)
        add_compile_options(-Werror)
    endif()

elseif(MSVC)
    # Disable specific MSVC warnings
    add_compile_options(
        /wd4996  # deprecated functions
        /wd4244  # conversion warnings
        /wd4267  # size_t conversion
    )
endif()
