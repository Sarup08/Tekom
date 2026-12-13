# 0023. Installable packaging (v0.1.0)

**Status:** Accepted
**Date:** 2026-12-13
**Deciders:** Sarup (request — "bridge the gap so the project is installable
and runnable by users"), Claude (implementation)

## Context

The v0.1.0 release prep surfaced the gap: the CMakeLists had **zero
`install()` rules** — `cmake --install` placed nothing, CPack's binary
generators would have produced empty archives, and
`scripts/package_release.py` was broken twice over (it ran `cmake ..`
without cd-ing into the build dir it created, and never enabled
`ENABLE_PACKAGING`, so `cpack` would have failed). `cmake/Packaging.cmake`
existed but was never included. Users could only build from source and run
from the build tree — not installable, not runnable after a restart of the
shell.

The repo builds a single unified `tekom` STATIC library (all subsystem
sources in one target; the sub-libraries `tekom_core`, `tekom_model`, … are
build structure, not a linking surface) plus the `run_server` executable and
six example programs. The server has no runtime data assets (the web UI is
compiled in, `--path` is an opt-in user directory).

## Decision

- **Install surface** (GNU layout via `GNUInstallDirs`):
  `run_server` → `${CMAKE_INSTALL_BINDIR}`, the unified `tekom` static
  lib → `${CMAKE_INSTALL_LIBDIR}`, `include/tekom/**` →
  `${CMAKE_INSTALL_INCLUDEDIR}` (`.DS_Store` excluded). Examples stay
  in-repo — they are dev tools run from the build tree, and installing six
  of them would bury the server in `bin/`. The sub-libraries are NOT
  installed: the unified target is self-contained, and eight archives would
  only make users guess which to link.
- **Packaging.cmake wired** into the root CMakeLists, still gated on
  `-DENABLE_PACKAGING=ON` (default OFF). **Generators narrowed to
  TGZ/ZIP** — the verified surface. DEB/RPM need dpkg/rpmbuild toolchains
  and DragNDrop wants an `.app` bundle; none ship for v0.1.0 (a generator
  that fails mid-release is worse than one that is missing).
- **`package_release.py` fixed**: clean tree under `<output_dir>/build`,
  configured `-DCMAKE_BUILD_TYPE=Release -DENABLE_PACKAGING=ON`, built with
  `--parallel <cpu_count>`, then `cpack` for BOTH the binary and the source
  (`CPackSourceConfig.cmake`) archives. The artifact version comes from
  `project()` in CMakeLists; the script's `version` argument is
  informational (as before).
- **`Version.cmake` stays unwired** — dead infra; `project(tekom VERSION
  0.1.0)` remains the single source of truth. Recorded in PROJECT-GAPS
  (wire-or-delete before the hardcoded duplicate can drift).
- **The binary package carries LICENSE + README** (installed to
  `${CMAKE_INSTALL_DOCDIR}`): Apache-2.0 §4 requires a distributed binary
  to reproduce the license, and CPack's TGZ/ZIP do NOT auto-embed
  `CPACK_RESOURCE_FILE_LICENSE` (that is DEB/RPM/NSIS metadata only).

## Consequences

- Users: build → `cmake --install build --prefix <dir>` → run the installed
  `run_server`; or download the TGZ/ZIP (source or binary) from a release.
- The install story is **source-first**: no per-platform prebuilt binaries
  (that needs CI + distribution infrastructure — a separate project, not
  attempted here).
- Two CMake 4.5 gotchas cost a debug cycle each and are now documented
  inline in `Packaging.cmake`: (1) CPack writes `CPackConfig.cmake` /
  `CPackSourceConfig.cmake` **when `include(CPack)` runs** — every `CPACK_*`
  set must come BEFORE the include, or the configs silently keep CPack's
  defaults (vendor "Humanity", generic license, default generators, no
  source ignores — which once sent cpack off to compress the 71 GiB `.tmp/`
  tree); (2) a multi-line string concatenation or a trailing `;` in
  `CPACK_SOURCE_IGNORE_FILES` creates an EMPTY regex element, and an empty
  regex matches everything → an empty source archive. File patterns must
  also carry no trailing slash (files have none; directory patterns do).
- Verification: `cmake --install` into a scratch prefix (tree layout +
  installed `run_server --help` exit 0); the fixed script run end-to-end
  producing four non-empty archives (binary TGZ/ZIP ≈ 2.6 MB each; source
  TGZ/ZIP ≈ 5 MB); the extracted binary archive's server runs; the source
  archive verified to contain LICENSE/CHANGELOG/README/CMakeLists + the
  full tree and to exclude every build dir, `.tmp/`, `.venv/`, `.cache/`,
  `.ruff_cache/`, `reference/`, `.git/`, and local-only files.

## Alternatives

- **Shared-library install**: `BUILD_SHARED_LIBS` would need soname/RPATH
  handling for `run_server`; the repo builds and links static everywhere —
  matching that is the smaller, honest diff.
- **Install the examples too**: one more line, but it pollutes `bin/` with
  dev tools that live in the repo anyway.
- **DEB/RPM/DragNDrop now**: unverifiable on this machine, need external
  toolchains or an app bundle — recorded, deferred until someone ships
  those formats.