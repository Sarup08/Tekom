// Coverage:
//   metal_backend matmul shader: 2x2 matrix multiply correctness end-to-end
// Run: ctest --output-on-failure
#include <iostream>
#include <vector>
#include <cstring>
#include <algorithm>

#include "tekom/test/test_common.h"

#import <Metal/Metal.h>

static const char* MATMUL_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

kernel void matmul_kernel(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& M [[buffer(3)]],
    constant const int& K [[buffer(4)]],
    constant const int& N [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= (uint)(M * N)) return;
    int row = gid / N;
    int col = gid % N;
    float sum = 0.0f;
    for (int k = 0; k < K; ++k)
        sum += A[row * K + k] * B[k * N + col];
    Out[row * N + col] = sum;
}
)METAL";

TEST(metal_matmul) {
    const int M = 2, K = 2, N = 2;
    std::vector<float> A = {1.0f, 2.0f, 3.0f, 4.0f};  // [[1,2],[3,4]]
    std::vector<float> B = {5.0f, 6.0f, 7.0f, 8.0f};  // [[5,6],[7,8]]
    std::vector<float> C(static_cast<size_t>(M * N), 0.0f);

    std::vector<float> ref(static_cast<size_t>(M * N), 0.0f);
    for (size_t i = 0; i < static_cast<size_t>(M); ++i)
        for (size_t j = 0; j < static_cast<size_t>(N); ++j)
            for (size_t k = 0; k < static_cast<size_t>(K); ++k)
                ref[i * static_cast<size_t>(N) + j] += A[i * static_cast<size_t>(K) + k] * B[k * static_cast<size_t>(N) + j];
    CHECK(ref[0] == 19.0f);
    CHECK(ref[1] == 22.0f);
    CHECK(ref[2] == 43.0f);
    CHECK(ref[3] == 50.0f);

    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    CHECK(device != nil);
    if (!device) return;

    NSError* error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:[NSString stringWithUTF8String:MATMUL_SHADER_SOURCE]
                                                  options:nil
                                                    error:&error];
    CHECK(library != nil);
    if (!library) return;

    id<MTLFunction> function = [library newFunctionWithName:@"matmul_kernel"];
    CHECK(function != nil);
    if (!function) return;

    id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&error];
    CHECK(pipeline != nil);
    if (!pipeline) return;

    id<MTLBuffer> A_buf = [device newBufferWithBytes:A.data() length:static_cast<NSUInteger>(M * K) * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> B_buf = [device newBufferWithBytes:B.data() length:static_cast<NSUInteger>(K * N) * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> C_buf = [device newBufferWithBytes:C.data() length:static_cast<NSUInteger>(M * N) * sizeof(float) options:MTLResourceStorageModeShared];

    id<MTLCommandQueue> command_queue = [device newCommandQueue];
    id<MTLCommandBuffer> command_buffer = [command_queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:A_buf offset:0 atIndex:0];
    [encoder setBuffer:B_buf offset:0 atIndex:1];
    [encoder setBuffer:C_buf offset:0 atIndex:2];

    int m_int = M, k_int = K, n_int = N;
    [encoder setBytes:&m_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&k_int length:sizeof(int) atIndex:4];
    [encoder setBytes:&n_int length:sizeof(int) atIndex:5];

    MTLSize threadgroup_size = MTLSizeMake(1, 1, 1);
    MTLSize grid_size = MTLSizeMake(M * N, 1, 1);
    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];
    [encoder endEncoding];
    [command_buffer commit];
    [command_buffer waitUntilCompleted];

    const float* c_ptr = (const float*)C_buf.contents;
    std::memcpy(C.data(), c_ptr, static_cast<size_t>(M * N) * sizeof(float));

    double max_err = 0.0;
    for (size_t i = 0; i < static_cast<size_t>(M * N); ++i)
        max_err = std::max(max_err, static_cast<double>(std::abs(ref[i] - C[i])));
    CHECK(max_err < 1e-3);
}

TEST_MAIN()
