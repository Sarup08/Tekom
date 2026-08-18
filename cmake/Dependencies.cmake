# Dependencies for tekom
# Handles external library detection and configuration

find_package(Threads REQUIRED)

# Optional: Boost (for filesystem, etc.)
option(ENABLE_BOOST "Enable Boost dependencies" OFF)
if(ENABLE_BOOST)
    find_package(Boost REQUIRED COMPONENTS filesystem system)
    if(Boost_FOUND)
        add_definitions(-DHAVE_BOOST)
    endif()
endif()

# Optional: nlohmann_json (for JSON parsing)
option(ENABLE_JSON "Enable nlohmann_json" OFF)
if(ENABLE_JSON)
    find_package(nlohmann_json REQUIRED)
    add_definitions(-DHAVE_JSON)
endif()
