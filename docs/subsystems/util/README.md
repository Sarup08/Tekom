# Util Subsystem

The util subsystem is the home for shared, framework-agnostic helper functions
(namespacing under `tekom::util`). As of this writing it is a **stub**: the library
target exists and is linked, but it contains no implementation yet.

## Where the code lives

| File | Role |
| --- | --- |
| `src/util/util.cpp` | The only source file. An empty stub. |
| `CMakeLists.txt:159` | `add_library(tekom_util STATIC src/util/util.cpp)`. |
| `CMakeLists.txt:201` | `src/util/util.cpp` is **also** listed in the main `tekom` library. |

There is no `include/tekom/util/` directory and no public header.

## Build

`tekom_util` is a `STATIC` library built from the single file
`src/util/util.cpp`. The file is compiled twice: once into `tekom_util` and once
into the unified `tekom` library. The namespace `tekom::util` is reserved.

## Architecture

Nothing is implemented yet. The file is:

```cpp
namespace tekom {
namespace util {
    // Utility functions will be added here
}
}
```

The CMake comment labels it "Utilities Library", indicating the intended purpose is
to collect small cross-subsystem utilities.

## Gaps / caveats

- **No code.** There is no function, constant, or header — the subsystem is a
  placeholder for future shared helpers.
- **Double compilation.** Because `util.cpp` is listed in both `tekom_util` and the
  main `tekom` library, it is compiled into two static libraries. This is harmless
  today (the translation unit is empty and namespace-scoped, so there is no
  duplicate-symbol risk) but is worth knowing before real code is added: if the two
  libraries are ever linked into the same executable, empty-but-defined symbols
  could collide.

## Integration

None yet — `tekom::util` is not referenced elsewhere in the codebase. When
shared helpers (string math, numeric limits, small containers) are added here, they
can be consumed by any subsystem that links `tekom_util`.
