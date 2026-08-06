#import <Metal/Metal.h>

#include "mlx_engine/llm/metal_layer_scheduler.h"
#include "mlx_engine/llm/layer_scheduler.h"
#include <memory>

namespace mlx_engine {

/**
 * @brief Factory function to create a MetalLayerScheduler.
 *
 * This function is in a separate .mm file because MetalLayerScheduler
 * includes Objective-C headers (Metal.framework) that cannot be included
 * from C++ (.cpp) files.
 *
 * @param config Scheduler configuration
 * @param backend The GPU backend (must be a Metal backend)
 * @param allocator Memory allocator for scratch buffers
 * @return unique_ptr to MetalLayerScheduler
 */
std::unique_ptr<LayerExecutionScheduler> create_metal_scheduler(
    const LayerSchedulerConfig& config,
    IBackend* backend,
    std::shared_ptr<IMemoryAllocator> allocator)
{
    return std::make_unique<MetalLayerScheduler>(config, backend, allocator);
}

} // namespace mlx_engine
