#include <iostream>
#include <memory>
#include "tekom/backend/backend.h"
#include "tekom/backend/cpu/cpu_backend.h"
#include "tekom/backend/backend_factory.h"

using namespace tekom;

int main() {
    std::cout << "=== Custom Backend Example ===" << std::endl;
    std::cout << std::endl;

    // Get the backend factory instance
    auto& factory = BackendFactory::instance();

    // Show available backends
    std::cout << "Available backends:" << std::endl;

    // Get CPU backend (always available)
    auto cpu_backend = factory.cpu_backend();
    if (cpu_backend) {
        std::cout << "  - cpu:simd (available)" << std::endl;
        std::cout << "    Backend ID: " << cpu_backend->backend_id() << std::endl;
        std::cout << "    Device type: " << static_cast<int>(cpu_backend->device_type()) << std::endl;
    }

    // Get Metal backend (if available)
    auto metal_backend = factory.metal_backend();
    if (metal_backend) {
        std::cout << "  - metal:gpu (available)" << std::endl;
        std::cout << "    Backend ID: " << metal_backend->backend_id() << std::endl;
        std::cout << "    Device type: " << static_cast<int>(metal_backend->device_type()) << std::endl;
    } else {
        std::cout << "  - metal:gpu (not available on this system)" << std::endl;
    }

    // Get CUDA backend (if available)
    auto cuda_backend = factory.cuda_backend();
    if (cuda_backend) {
        std::cout << "  - cuda:gpu (available)" << std::endl;
        std::cout << "    Backend ID: " << cuda_backend->backend_id() << std::endl;
        std::cout << "    Device type: " << static_cast<int>(cuda_backend->device_type()) << std::endl;
    } else {
        std::cout << "  - cuda:gpu (not available on this system)" << std::endl;
    }

    std::cout << std::endl;

    // Print summary
    std::cout << "Factory summary:" << std::endl;
    std::cout << factory.summary();

    std::cout << "Custom backend example complete!" << std::endl;

    return 0;
}
