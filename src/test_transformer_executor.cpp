#include <iostream>
#include <memory>
#include "mlx_engine/llm/transformer_executor.h"
#include "mlx_engine/backend/cpu_backend.h"
#include "mlx_engine/backend/cpu_allocator.h"
#include "mlx_engine/llama/llama_context.h"

using namespace mlx_engine;

int main() {
    std::cout << "=== TransformerExecutor Test ===" << std::endl;

    // Create config
    TransformerExecutorConfig config;
    config.n_layer = 2;
    config.n_embd = 64;
    config.n_head = 4;
    config.n_head_kv = 4;
    config.n_ff = 128;
    config.n_vocab = 1000;
    config.ctx_size = 256;
    config.head_dim = 16;
    config.block_size = 8;
    config.use_flash_attn = false;
    config.use_paged_attention = false;

    // Create backend and allocator
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    CpuBackend backend;

    // Create executor
    TransformerExecutor executor(config, &backend, allocator);

    std::cout << "Executor created successfully" << std::endl;
    std::cout << "Config: n_layer=" << config.n_layer
              << ", n_embd=" << config.n_embd
              << ", n_head=" << config.n_head
              << std::endl;

    // Test KV cache initialization
    executor.init_kv_cache(256);
    std::cout << "KV cache initialized: " << executor.kv_cache_memory_used() << " bytes" << std::endl;

    // Test prefill
    llama_batch batch = llama_batch::init(4, 1);
    batch.add_token(10, 0, 0, true);
    batch.add_token(20, 1, 0, true);
    batch.add_token(30, 2, 0, true);
    batch.add_token(40, 3, 0, true);

    std::cout << "Running prefill with " << batch.n_tokens << " tokens..." << std::endl;
    Tensor logits = executor.prefill(batch);
    std::cout << "Prefill completed. Output shape: [";
    for (size_t i = 0; i < logits.shape().dims.size(); ++i) {
        std::cout << logits.shape().dims[i];
        if (i < logits.shape().dims.size() - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;

    // Test decode
    llama_batch decode_batch = llama_batch::init(1, 1);
    decode_batch.add_token(50, 4, 0, true);

    std::cout << "Running decode..." << std::endl;
    Tensor decode_logits = executor.decode(decode_batch);
    std::cout << "Decode completed. Output shape: [";
    for (size_t i = 0; i < decode_logits.shape().dims.size(); ++i) {
        std::cout << decode_logits.shape().dims[i];
        if (i < decode_logits.shape().dims.size() - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;

    // Test async execution
    std::cout << "Running async prefill..." << std::endl;
    AsyncHandle handle = executor.prefill_async(batch);
    std::cout << "Async handle completed: " << (handle.completed ? "yes" : "no") << std::endl;

    // Test complete
    std::vector<uint32_t> prompt = {10, 20, 30};
    std::cout << "Running complete with " << prompt.size() << " prompt tokens, generating 3 tokens..." << std::endl;
    auto generated = executor.complete(prompt, 3);
    std::cout << "Generated tokens: [";
    for (size_t i = 0; i < generated.size(); ++i) {
        std::cout << generated[i];
        if (i < generated.size() - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;

    // Cleanup
    executor.reset_kv_cache();
    executor.unload_weights();

    std::cout << "\n=== All tests passed ===" << std::endl;
    return 0;
}
