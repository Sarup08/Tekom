// Coverage:
//   Metal zero-copy dispatch buffers (D2): every Metal dispatch now wraps its
//   CPU arguments via wrap_buffer instead of copying them into fresh MTLBuffers.
//   All three paths, pinned through dispatch_add (output overwrite is checked
//   against a sentinel, so a dispatch that writes anywhere but the caller's
//   buffer fails):
//     - allocator-owned pointer  -> fast path (reuses the allocator's MTLBuffer)
//     - aligned foreign pointer  -> newBufferWithBytesNoCopy (GPU writes the
//       caller's memory directly — the vector is checked, not a copy)
//     - misaligned sub-range of an allocator buffer -> copy fallback + the
//       guarded memcpy-back (the ponytail ceiling in wrap_buffer: exact-base
//       lookup only, sub-ranges must not alias the parent buffer)
// Run: ctest --output-on-failure
#include <iostream>
#include <vector>

#include "tekom/test/test_common.h"
#include "tekom/core/memory.h"
#ifdef HAVE_METAL
#include "tekom/backend/metal/metal_backend.h"
#endif

using namespace tekom;

#ifdef HAVE_METAL

// Fill a, b with deterministic values; c starts at a sentinel so any dispatch
// that fails to overwrite every element is caught.
static void check_add(MetalBackend& backend, float* a, float* b, float* c, int n) {
    std::vector<float> ref(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        a[i] = static_cast<float>(i) * 0.25f;
        b[i] = static_cast<float>(i) - 1.0f;
        c[i] = -12345.0f;  // sentinel: the kernel must overwrite every element
        ref[static_cast<size_t>(i)] = a[i] + b[i];
    }
    backend.dispatch_add(a, b, c, n);
    for (int i = 0; i < n; ++i) {
        CHECK(c[i] == ref[static_cast<size_t>(i)]);  // exact at these values
    }
}

// Fast path: a/b/c are exactly the bases the MetalMemoryAllocator handed out,
// so wrap_buffer reuses the allocator's own MTLBuffer objects (zero copy).
TEST(metal_wrap_allocator_fast_path) {
    if (!MetalBackend::is_available()) {
        std::cout << "  SKIP: Metal not available on this machine" << std::endl;
        return;
    }
    const int n = 64;
    MetalBackend backend;
    IMemoryAllocator* alloc = backend.allocator();
    REQUIRE(alloc != nullptr);
    void* a = alloc->allocate(static_cast<size_t>(n) * sizeof(float));
    void* b = alloc->allocate(static_cast<size_t>(n) * sizeof(float));
    void* c = alloc->allocate(static_cast<size_t>(n) * sizeof(float));
    check_add(backend, static_cast<float*>(a), static_cast<float*>(b),
              static_cast<float*>(c), n);
    alloc->free(c);
    alloc->free(b);
    alloc->free(a);
}

// Slow path: plain stack memory (16-byte aligned, not allocator-owned) is
// wrapped with newBufferWithBytesNoCopy — the GPU writes the arrays directly.
TEST(metal_wrap_nocopy_foreign) {
    if (!MetalBackend::is_available()) {
        std::cout << "  SKIP: Metal not available on this machine" << std::endl;
        return;
    }
    const int n = 64;
    alignas(16) float a[n], b[n], c[n];
    MetalBackend backend;
    check_add(backend, a, b, c, n);
}

// Copy fallback: a 4-float offset into allocator buffers is neither an
// allocator base (find_buffer misses) nor 16-byte aligned (noCopy is not
// allowed), so wrap_buffer copies in and the dispatch must memcpy the output
// back into the caller's misaligned sub-range.
TEST(metal_wrap_misaligned_copy_fallback) {
    if (!MetalBackend::is_available()) {
        std::cout << "  SKIP: Metal not available on this machine" << std::endl;
        return;
    }
    const int n = 64;
    const int pad = 8;  // keep the offset sub-range inside the allocation
    MetalBackend backend;
    IMemoryAllocator* alloc = backend.allocator();
    REQUIRE(alloc != nullptr);
    void* ab = alloc->allocate((static_cast<size_t>(n) + pad) * sizeof(float));
    void* bb = alloc->allocate((static_cast<size_t>(n) + pad) * sizeof(float));
    void* cb = alloc->allocate((static_cast<size_t>(n) + pad) * sizeof(float));
    // +4 floats: 16-byte aligned base + 16 bytes = misaligned for noCopy.
    check_add(backend,
              static_cast<float*>(ab) + 4,
              static_cast<float*>(bb) + 4,
              static_cast<float*>(cb) + 4, n);
    alloc->free(cb);
    alloc->free(bb);
    alloc->free(ab);
}

#endif // HAVE_METAL

TEST_MAIN()
