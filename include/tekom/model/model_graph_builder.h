#pragma once

#include "tekom/model/model_graph.h"

namespace tekom {

class llama_model;

/**
 * @brief Build the ModelGraph a model runs as, from GGUF metadata + tensor
 *        presence.
 *
 * The single builder for GGUF name-family models (Llama/MiniCPM5, LFM2
 * shortconv hybrids, Qwen2/3, and unrecognized archs with standard names).
 * Structure is read from *tensor presence*, not the arch enum, so an arch id
 * the parser does not know still builds correctly when its names are standard
 * (weight-presence-driven, like the executor's own routing). The arch enum
 * gates exactly one policy: the classic GPT-2/GPT-J/BLOOM/GPT-bigcode family
 * adds sinusoidal positional embeddings; every RoPE arch gets position from
 * Q/K rotation only.
 *
 * Per-block structure detected from presence:
 *   - shortconv block  ← blk.i.shortconv.in_proj  (LFM2)
 *   - QK norm          ← blk.i.attn_q_norm && blk.i.attn_k_norm (Qwen/Gemma)
 *   - attention gate   ← blk.i.attn_gate          (Qwen3)
 * head_dim comes from the O projection's input dim (blk.0.attn_output is
 * [n_head*head_dim, n_embd], stored innermost-first), falling back to
 * n_embd/n_head — some archs (MiniCPM) have n_head*head_dim != n_embd.
 */
ModelGraph build_model_graph(const llama_model& model);

}  // namespace tekom
