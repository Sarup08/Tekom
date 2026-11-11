#pragma once

#include "tekom/model/model_graph.h"

namespace tekom {

/**
 * @brief Test helper: a uniform all-Softmax ModelGraph for executor tests that
 *        drive the executor directly (no GGUF model to build from).
 *
 * Every layer gets the same dims, default Standard RoPE, and no QK norm /
 * gate. head_dim defaults to n_embd/n_head (the standard-arch case); pass it
 * explicitly for non-standard head widths.
 */
inline ModelGraph make_test_graph(int32_t n_layer, int32_t n_embd, int32_t n_head,
                                  int32_t n_head_kv, int32_t n_ff, int32_t n_vocab,
                                  int32_t head_dim = 0) {
    ModelGraph g;
    g.embed.n_embd = n_embd;
    g.embed.n_vocab = n_vocab;
    g.final_norm.kind = NormKind::RMS;
    // Same base naming rule the real builder fills (SyntheticModel injects
    // "tok_embeddings.weight").
    g.name_map["tok_embeddings"] = "token_embd";
    if (head_dim <= 0) head_dim = n_embd / n_head;
    g.layers.resize(static_cast<size_t>(n_layer));
    for (auto& layer : g.layers) {
        layer.attn.n_head = n_head;
        layer.attn.n_head_kv = n_head_kv;
        layer.attn.head_dim = head_dim;
        layer.ffn.n_ff = n_ff;
    }
    return g;
}

}  // namespace tekom
