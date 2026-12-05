#pragma once

// Qwen4 (GGUF arch "qwen4exp") metadata parsing and validation.
//
// Qwen4 keeps the Qwen3.5 Gated DeltaNet hybrid schedule and MoE FFN but adds
// hyper-connection residual streams, a Qwen Sparse Attention (QSA) indexer and a
// hashed n-gram embedding. Every key here is validated fail-closed: a missing or
// inconsistent value rejects the load instead of warning, because each one
// silently changes outputs when wrong.

#include <cstdint>
#include <string>
#include <vector>

#include "densecore/models/model_types.h"

struct gguf_context;

namespace densecore::models {

// Parses the Qwen4-only keys under `<arch_prefix>.` into `out`.
// `n_layer` is the executable trunk depth (block_count minus nextn layers) and
// `layer_is_ssm` the resolved linear-attention mask for those layers.
bool ParseQwen4HyperParams(const gguf_context* ctx, const std::string& arch_prefix, uint32_t n_layer,
                           const std::vector<uint8_t>& layer_is_ssm, Qwen4HyperParams* out, std::string* error);

// Row count the hashed n-gram table must have at least: max(offset + vocab).
uint64_t Qwen4PleRequiredRows(const Qwen4HyperParams& params);

// Computes the PLE table row of every n-gram head for one token, matching the
// llama.cpp qwen4exp reference (llm_graph_input_qwen4exp_ple::set_input):
//   ctx[0] = token, ctx[s] = s-th predecessor; a predecessor that is missing
//   (negative) or equal to EOS cuts the window, and every slot at or before
//   the cut reads as EOS. For n in [2, ngram]:
//   mixed = XOR_j (ctx[j] * multiplier[j]) over j < n (uint64 wrap-around),
//   row[h] = mixed % vocab[h] + offset[h] for the heads_per_ngram heads of n.
// `predecessors` holds ple_ngram_size - 1 tokens, nearest first; pass -1 for
// a missing one. `rows` receives ple_n_heads entries.
void Qwen4PleHashRows(const Qwen4HyperParams& params, int32_t token, const int32_t* predecessors, int32_t* rows);

}  // namespace densecore::models
