#include "mlx_engine/backend/metal_backend.h"
#include <iostream>

#ifdef __APPLE__
#include <Metal/Metal.h>
#endif

namespace mlx_engine {

MetalBackend::MetalBackend() {
#ifdef __APPLE__
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
        std::cerr << "[MetalBackend] No Metal device found. Falling back to CPU." << std::endl;
        return;
    }
    std::cout << "[MetalBackend] Metal backend ready (device: "
              << [device name].UTF8String << ")" << std::endl;
#else
    std::cerr << "[MetalBackend] Metal not available on this platform." << std::endl;
#endif
}

MetalBackend::~MetalBackend() = default;

bool MetalBackend::is_available() {
#ifdef __APPLE__
    return MTLCreateSystemDefaultDevice() != nil;
#else
    return false;
#endif
}

} // namespace mlx_engine
