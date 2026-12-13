# Packaging Configuration for tekom
# Handles release packaging and distribution

option(ENABLE_PACKAGING "Enable packaging targets" OFF)

if(ENABLE_PACKAGING)
    set(CPACK_PACKAGE_NAME "tekom")
    set(CPACK_PACKAGE_VERSION "${PROJECT_VERSION}")
    set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "High-performance C++ inference engine for LLMs")
    set(CPACK_PACKAGE_VENDOR "Tekom Project")
    set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_SOURCE_DIR}/LICENSE")
    set(CPACK_RESOURCE_FILE_README "${CMAKE_SOURCE_DIR}/README.md")

    # Source packaging — the repo tree minus build dirs, scratch, the
    # third-party reference checkout, and local-only files. ONE single-line
    # string, NO trailing semicolon: multi-line concatenation or a trailing
    # ";" creates an EMPTY regex element, and an empty regex matches
    # everything → an empty source archive (hit us on CMake 4.5). Patterns
    # are REGEXES matched against absolute paths. DIRECTORY patterns keep
    # the trailing slash; FILE patterns must NOT have one (files carry no
    # trailing slash — a "/\.DS_Store/" pattern leaks the file, verified).
    # "/build[^/]*/" covers build/, build-asan/, build-tsan/, …
    set(CPACK_SOURCE_GENERATOR "TGZ;ZIP")
    set(CPACK_SOURCE_IGNORE_FILES "/\\.git/;/build[^/]*/;/__cmake_systeminformation/;/\\.tmp/;/\\.venv/;/\\.cache/;/\\.ruff_cache/;/Testing/;/reference/;/goldenref/;/standards/;/\\.claude/;/\\.DS_Store;/compile_commands\\.json;/\\.plan\\.md;/AGENTS_ref\\.md")
# Internal working material — never in a published source package: the local
# ledgers, contributor/internal docs (AGENTS.md, PRD.md, repo_map.md,
# templates/), internal phase reports (docs/reports/), and the dev scripts
# the team keeps out of the repo (.git/info/exclude; the three release-
# critical scripts — package_release, memory_watcher, sanitize_check — stay
# tracked and packaged).
set(CPACK_SOURCE_IGNORE_FILES "${CPACK_SOURCE_IGNORE_FILES};/PONYTAIL-DEBT\\.md;/PROJECT-GAPS\\.md;/AGENTS\\.md;/PRD\\.md;/repo_map\\.md;/templates/;/docs/reports/;/scripts/build\\.sh;/scripts/clean\\.sh;/scripts/configure\\.sh;/scripts/download_models\\.py;/scripts/download_test_data\\.py;/scripts/format\\.sh;/scripts/generate_docs\\.py;/scripts/lint\\.sh;/scripts/profile_cpu\\.sh;/scripts/profile_cuda\\.sh;/scripts/run_benchmarks\\.sh;/scripts/run_tests\\.sh;/\\.current_goal\\.md;/__pycache__/")

    # Binary packaging — TGZ/ZIP only: the verified surface (ADR 0023).
    # DEB/RPM need dpkg/rpmbuild toolchains and DragNDrop wants an .app
    # bundle; none ship for v0.1.0. A generator that fails mid-release
    # is worse than one that is missing — add them when someone actually
    # packages for those formats.
    set(CPACK_GENERATOR "TGZ;ZIP")

    # MUST stay last: CPack writes CPackConfig.cmake / CPackSourceConfig.cmake
    # when it is INCLUDED (CMake 4.5 hit us here) — every CPACK_* variable
    # above must be set BEFORE this line, or the configs silently get
    # CPack's defaults: vendor "Humanity", a generic license, default
    # generators, and NO source ignores (which once sent cpack off to
    # compress the entire 71 GiB .tmp/ tree).
    include(CPack)
endif()