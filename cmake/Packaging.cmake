# Packaging Configuration for tekom
# Handles release packaging and distribution

option(ENABLE_PACKAGING "Enable packaging targets" OFF)

if(ENABLE_PACKAGING)
    include(CPack)

    set(CPACK_PACKAGE_NAME "tekom")
    set(CPACK_PACKAGE_VERSION "${PROJECT_VERSION}")
    set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "High-performance C++ inference engine for LLMs")
    set(CPACK_PACKAGE_VENDOR "Tekom Project")
    set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_SOURCE_DIR}/LICENSE")
    set(CPACK_RESOURCE_FILE_README "${CMAKE_SOURCE_DIR}/README.md")

    # Source packaging
    set(CPACK_SOURCE_GENERATOR "TGZ;ZIP")
    set(CPACK_SOURCE_IGNORE_FILES "/build/;/\\.git/;/\\.DS_Store/")

    # Binary packaging
    set(CPACK_GENERATOR "TGZ;ZIP;DEB;RPM")

    if(APPLE)
        set(CPACK_GENERATOR "TGZ;ZIP;DragNDrop")
    elseif(UNIX)
        set(CPACK_GENERATOR "TGZ;ZIP;DEB;RPM")
    elseif(WIN32)
        set(CPACK_GENERATOR "ZIP;NSIS")
    endif()
endif()
