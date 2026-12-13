# 0024. Homebrew formula (source-build, in-repo)

**Status:** Accepted
**Date:** 2026-12-13
**Deciders:** Sarup (request — "add homebrew support"), Claude (implementation)

## Context

v0.1.0 became installable via `cmake --install` + CPack archives (ADR 0023).
Homebrew is the standard installer path on macOS/Linuxbrew, and the request
is to support it. Constraints that shaped the design:

- The release is **not published yet** (tag + push are gated on the user's
  go), so a stable-URL formula cannot have its real `sha256` until then.
- The GitHub repo is named `Tekom`, **not** `homebrew-tekom` — Homebrew's
  one-argument `brew tap user/repo` only resolves repos named
  `homebrew-<repo>` (docs.brew.sh/Taps), so users need the two-argument
  tap form with an explicit URL (or a dedicated tap repo — rejected below).
- There is no CI infrastructure for **bottles** (prebuilt binary pours).
- Linux builds are unverified on this machine; `project()` requests OBJCXX
  unconditionally, which is the suspect if a Linux configure ever breaks
  (the one-line fix — OBJCXX behind `if(APPLE)` — waits for evidence).

## Decision

- **`Formula/tekom.rb` in the main repo** — the formula ships and versions
  with the code it packages. Install:
  `brew tap Sarup08/Tekom https://github.com/Sarup08/Tekom` then
  `brew install Sarup08/Tekom/tekom`; a `head` block (branch `main`) allows
  `--HEAD` installs without waiting for a tag.
- **Source-build formula, no bottles for v0.1.0**: build only the
  `run_server` target (which pulls the unified `tekom` library as a
  dependency — the 101 test binaries and examples are not the product),
  install the full prefix (`bin`/`lib`/`include`/doc per ADR 0023, including
  the LICENSE the binary package must carry), and a `test do` block of
  `run_server --help`. `depends_on "cmake" => :build` is the only
  dependency — the engine has none.
- **Stable-URL activation procedure**: the formula's `url` points at the
  v0.1.0 tag archive with a placeholder `sha256` + a `TODO(release)`
  comment. After the tag is pushed, `brew install --build-from-source` (or
  `brew fetch`) prints the real checksum on mismatch — paste it in and
  commit. Until then `--HEAD` is the working path.
- **Verification done locally**: a `file://`-URL variant of the formula
  (real sha of the locally produced source archive) installed via
  `brew install --build-from-source` end-to-end, including the test block.

## Consequences

- Users get a working `brew install` once the release is published; the
  formula is honest in the meantime (placeholder sha fails loudly, `--HEAD`
  works post-push).
- Linuxbrew: Metal auto-off (`Metal.cmake` is `APPLE`-gated); the formula
  does not gate on OS, but the Linux build is unverified from this machine
  (see Context — OBJCXX suspect).
- Source builds take minutes on the user's machine (no bottles) —
  acceptable for v0.1.0; the compile is the same one `cmake --install`
  does.

## Alternatives

- **Dedicated `homebrew-tekom` tap repo**: the one-word `brew tap
  Sarup08/tekom` UX is cleaner, but it is a second repo to create, push,
  and keep in sync with the main one (drift). Revisit if the project grows
  a user base.
- **Bottles via GitHub Actions** (homebrew-bot or test-bot): the real
  binary-install path — needs CI + a published release + (for the cleanest
  flow) the tap repo. Recorded follow-up, not attempted.
- **Raw-URL formula install** (`brew install https://.../tekom.rb`): works
  without any tap, but is not a standard UX and hides the formula from
  `brew search`.