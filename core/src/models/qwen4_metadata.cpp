#include "densecore/models/qwen4_metadata.h"

#include <gguf.h>

#include <algorithm>
#include <limits>

namespace densecore::models {
namespace {

constexpr uint32_t kMaxPleNgram = 8;   // llama.cpp LLAMA_MAX_PLE_NGRAM
constexpr uint32_t kMaxPleHeads = 64;  // llama.cpp LLAMA_MAX_PLE_HEADS

bool Fail(std::string* error, const std::string& message) {
    if (error) {
        *error = "invalid Qwen4 metadata: " + message;
    }
    return false;
}

int FindKey(const gguf_context* ctx, const std::string& prefix, const char* suffix) {
    return static_cast<int>(gguf_find_key(ctx, (prefix + "." + suffix).c_str()));
}

// Reads an unsigned scalar stored as any GGUF integer type.
bool ReadUnsigned(const gguf_context* ctx, int idx, uint64_t* out) {
    switch (gguf_get_kv_type(ctx, idx)) {
    case GGUF_TYPE_UINT8: *out = gguf_get_val_u8(ctx, idx); return true;
    case GGUF_TYPE_UINT16: *out = gguf_get_val_u16(ctx, idx); return true;
    case GGUF_TYPE_UINT32: *out = gguf_get_val_u32(ctx, idx); return true;
    case GGUF_TYPE_UINT64: *out = gguf_get_val_u64(ctx, idx); return true;
    case GGUF_TYPE_INT8: {
        const int8_t v = gguf_get_val_i8(ctx, idx);
        if (v < 0) return false;
        *out = static_cast<uint64_t>(v);
        return true;
    }
    case GGUF_TYPE_INT16: {
        const int16_t v = gguf_get_val_i16(ctx, idx);
        if (v < 0) return false;
        *out = static_cast<uint64_t>(v);
        return true;
    }
    case GGUF_TYPE_INT32: {
        const int32_t v = gguf_get_val_i32(ctx, idx);
        if (v < 0) return false;
        *out = static_cast<uint64_t>(v);
        return true;
    }
    case GGUF_TYPE_INT64: {
        const int64_t v = gguf_get_val_i64(ctx, idx);
        if (v < 0) return false;
        *out = static_cast<uint64_t>(v);
        return true;
    }
    default: return false;
    }
}

bool RequireU32(const gguf_context* ctx, const std::string& prefix, const char* suffix, uint32_t* out,
                std::string* error) {
    const int idx = FindKey(ctx, prefix, suffix);
    if (idx < 0) {
        return Fail(error, prefix + "." + suffix + " is missing");
    }
    uint64_t value = 0;
    if (!ReadUnsigned(ctx, idx, &value) || value > std::numeric_limits<uint32_t>::max()) {
        return Fail(error, prefix + "." + suffix + " is not a non-negative 32-bit integer");
    }
    *out = static_cast<uint32_t>(value);
    return true;
}

// Reads an unsigned integer array of any GGUF integer element type.
bool ReadUnsignedArray(const gguf_context* ctx, const std::string& prefix, const char* suffix,
                       std::vector<uint64_t>* out, std::string* error) {
    const std::string key = prefix + "." + suffix;
    const int idx = FindKey(ctx, prefix, suffix);
    if (idx < 0) {
        return Fail(error, key + " is missing");
    }
    if (gguf_get_kv_type(ctx, idx) != GGUF_TYPE_ARRAY) {
        return Fail(error, key + " is not an array");
    }
    const size_t n = gguf_get_arr_n(ctx, idx);
    const void* data = gguf_get_arr_data(ctx, idx);
    if (n == 0 || !data) {
        return Fail(error, key + " is empty");
    }
    out->assign(n, 0);
    auto copy_signed = [&](auto* typed) {
        for (size_t i = 0; i < n; ++i) {
            if (typed[i] < 0) return false;
            (*out)[i] = static_cast<uint64_t>(typed[i]);
        }
        return true;
    };
    auto copy_unsigned = [&](auto* typed) {
        for (size_t i = 0; i < n; ++i) (*out)[i] = static_cast<uint64_t>(typed[i]);
        return true;
    };
    bool ok = false;
    switch (gguf_get_arr_type(ctx, idx)) {
    case GGUF_TYPE_UINT8: ok = copy_unsigned(static_cast<const uint8_t*>(data)); break;
    case GGUF_TYPE_UINT16: ok = copy_unsigned(static_cast<const uint16_t*>(data)); break;
    case GGUF_TYPE_UINT32: ok = copy_unsigned(static_cast<const uint32_t*>(data)); break;
    case GGUF_TYPE_UINT64: ok = copy_unsigned(static_cast<const uint64_t*>(data)); break;
    case GGUF_TYPE_INT8: ok = copy_signed(static_cast<const int8_t*>(data)); break;
    case GGUF_TYPE_INT16: ok = copy_signed(static_cast<const int16_t*>(data)); break;
    case GGUF_TYPE_INT32: ok = copy_signed(static_cast<const int32_t*>(data)); break;
    case GGUF_TYPE_INT64: ok = copy_signed(static_cast<const int64_t*>(data)); break;
    default: return Fail(error, key + " has a non-integer element type");
    }
    if (!ok) {
        return Fail(error, key + " has a negative entry");
    }
    return true;
}

bool ParsePle(const gguf_context* ctx, const std::string& prefix, uint32_t n_layer,
              const std::vector<uint8_t>& layer_is_ssm, Qwen4HyperParams* out, std::string* error) {
    if (FindKey(ctx, prefix, "ple.layers") < 0) {
        // No n-gram table: the model runs without the PLE module.
        return true;
    }
    std::vector<uint64_t> ple_layers;
    if (!ReadUnsignedArray(ctx, prefix, "ple.layers", &ple_layers, error)) return false;
    if (ple_layers.size() != 1) {
        // llama.cpp holds one set of hash constants, so it rejects several PLE layers too.
        return Fail(error, "exactly one PLE layer is supported, got " + std::to_string(ple_layers.size()));
    }
    if (ple_layers[0] >= n_layer) {
        return Fail(error, "PLE layer " + std::to_string(ple_layers[0]) + " is outside the trunk");
    }
    const size_t ple_layer = static_cast<size_t>(ple_layers[0]);
    if (ple_layer >= layer_is_ssm.size() || layer_is_ssm[ple_layer] == 0) {
        // The PLE conv history lives beside the linear-attention recurrent state.
        return Fail(error, "PLE layer " + std::to_string(ple_layer) + " is not a linear-attention layer");
    }
    out->ple_layer = static_cast<int32_t>(ple_layer);

    if (!RequireU32(ctx, prefix, "ple.ngram_size", &out->ple_ngram_size, error) ||
        !RequireU32(ctx, prefix, "ple.heads_per_ngram", &out->ple_heads_per_ngram, error) ||
        !RequireU32(ctx, prefix, "ple.conv_kernel", &out->ple_conv_kernel, error) ||
        !RequireU32(ctx, prefix, "embedding_length_per_layer_input", &out->ple_head_dim, error)) {
        return false;
    }
    uint32_t eos = 0;
    if (!RequireU32(ctx, prefix, "ple.eos_token_id", &eos, error)) return false;
    if (eos > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
        return Fail(error, "ple.eos_token_id does not fit a token id");
    }
    out->ple_eos_token_id = static_cast<int32_t>(eos);
    if (FindKey(ctx, prefix, "ple.image_token_id") >= 0) {
        uint32_t image = 0;
        if (!RequireU32(ctx, prefix, "ple.image_token_id", &image, error)) return false;
        if (image > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
            return Fail(error, "ple.image_token_id does not fit a token id");
        }
        out->ple_image_token_id = static_cast<int32_t>(image);
    }

    if (out->ple_ngram_size < 2 || out->ple_ngram_size > kMaxPleNgram) {
        return Fail(error, "ple.ngram_size " + std::to_string(out->ple_ngram_size) + " is outside [2, 8]");
    }
    if (out->ple_heads_per_ngram == 0 || out->ple_conv_kernel == 0 || out->ple_head_dim == 0) {
        return Fail(error, "PLE heads_per_ngram, conv_kernel and embedding_length_per_layer_input must be positive");
    }
    const uint64_t n_heads = static_cast<uint64_t>(out->ple_ngram_size - 1) * out->ple_heads_per_ngram;
    if (n_heads == 0 || n_heads > kMaxPleHeads) {
        return Fail(error, "PLE head count " + std::to_string(n_heads) + " is outside [1, 64]");
    }
    out->ple_n_heads = static_cast<uint32_t>(n_heads);

    std::vector<uint64_t> offsets;
    std::vector<uint64_t> vocab_sizes;
    if (!ReadUnsignedArray(ctx, prefix, "ple.layer_multipliers", &out->ple_layer_multipliers, error) ||
        !ReadUnsignedArray(ctx, prefix, "ple.head_offsets", &offsets, error) ||
        !ReadUnsignedArray(ctx, prefix, "ple.head_vocab_sizes", &vocab_sizes, error)) {
        return false;
    }
    // A short array would leave hash constants at zero and silently collapse n-grams.
    if (out->ple_layer_multipliers.size() < out->ple_ngram_size) {
        return Fail(error, "ple.layer_multipliers has fewer than ngram_size entries");
    }
    out->ple_layer_multipliers.resize(out->ple_ngram_size);
    if (offsets.size() < out->ple_n_heads || vocab_sizes.size() < out->ple_n_heads) {
        return Fail(error, "ple.head_offsets / ple.head_vocab_sizes have fewer entries than PLE heads");
    }
    out->ple_head_offsets.resize(out->ple_n_heads);
    out->ple_head_vocab_sizes.resize(out->ple_n_heads);
    constexpr uint64_t kInt32Max = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
    for (uint32_t h = 0; h < out->ple_n_heads; ++h) {
        if (vocab_sizes[h] == 0 || offsets[h] > kInt32Max || vocab_sizes[h] > kInt32Max ||
            offsets[h] + vocab_sizes[h] > kInt32Max) {
            return Fail(error, "PLE head " + std::to_string(h) + " range does not fit an int32 row index");
        }
        out->ple_head_offsets[h] = static_cast<uint32_t>(offsets[h]);
        out->ple_head_vocab_sizes[h] = static_cast<uint32_t>(vocab_sizes[h]);
    }
    return true;
}

}  // namespace

bool ParseQwen4HyperParams(const gguf_context* ctx, const std::string& arch_prefix, uint32_t n_layer,
                           const std::vector<uint8_t>& layer_is_ssm, Qwen4HyperParams* out, std::string* error) {
    if (!ctx || !out) {
        return Fail(error, "null GGUF context");
    }
    Qwen4HyperParams params;

    if (!RequireU32(ctx, arch_prefix, "hyper_connection.count", &params.hc_count, error) ||
        !RequireU32(ctx, arch_prefix, "hyper_connection.low_rank", &params.hc_low_rank, error)) {
        return false;
    }
    // transformers, vLLM and SGLang all reject hc_count <= 1: there is nothing to mix.
    if (params.hc_count <= 1) {
        return Fail(error, "hyper_connection.count must be greater than one");
    }
    if (params.hc_low_rank == 0) {
        return Fail(error, "hyper_connection.low_rank must be positive");
    }

    if (!RequireU32(ctx, arch_prefix, "attention.indexer.head_count", &params.indexer_n_head, error) ||
        !RequireU32(ctx, arch_prefix, "attention.indexer.key_length", &params.indexer_head_dim, error) ||
        !RequireU32(ctx, arch_prefix, "attention.indexer.top_k", &params.indexer_top_k, error)) {
        return false;
    }
    if (params.indexer_n_head == 0 || params.indexer_head_dim == 0 || params.indexer_top_k == 0) {
        return Fail(error, "attention.indexer head_count, key_length and top_k must be positive");
    }

    if (layer_is_ssm.size() < n_layer) {
        return Fail(error, "hybrid layer schedule is shorter than the trunk");
    }
    std::vector<uint64_t> ratios;
    if (!ReadUnsignedArray(ctx, arch_prefix, "attention.compress_ratios", &ratios, error)) return false;
    if (ratios.size() < n_layer) {
        return Fail(error, "attention.compress_ratios has fewer entries than trunk layers");
    }
    for (uint32_t il = 0; il < n_layer; ++il) {
        const uint64_t r = ratios[il];
        const bool is_attention = layer_is_ssm[il] == 0;
        if (!is_attention) {
            if (r != 0) {
                return Fail(error, "linear-attention layer " + std::to_string(il) + " has a QSA compress ratio");
            }
            continue;
        }
        if (r == 0) {
            // Dense attention layers exist in llama.cpp's generic loader, but no
            // Qwen4 checkpoint ships one and DenseCore has not validated that mix.
            return Fail(error, "full-attention layer " + std::to_string(il) + " has no QSA compress ratio");
        }
        if (params.indexer_compress_ratio != 0 && r != params.indexer_compress_ratio) {
            return Fail(error, "QSA layers must share one compress ratio");
        }
        params.indexer_compress_ratio = static_cast<uint32_t>(r);
    }
    if (params.indexer_compress_ratio == 0) {
        return Fail(error, "no QSA attention layer in the trunk");
    }
    if (params.indexer_compress_ratio == 1 || params.indexer_top_k % params.indexer_compress_ratio != 0) {
        return Fail(error, "QSA needs a compress ratio above one that divides indexer top_k");
    }

    if (!ParsePle(ctx, arch_prefix, n_layer, layer_is_ssm, &params, error)) {
        return false;
    }

    *out = std::move(params);
    return true;
}

uint64_t Qwen4PleRequiredRows(const Qwen4HyperParams& params) {
    uint64_t rows = 0;
    for (uint32_t h = 0;
         h < params.ple_n_heads && h < params.ple_head_offsets.size() && h < params.ple_head_vocab_sizes.size(); ++h) {
        rows = std::max<uint64_t>(rows,
                                  static_cast<uint64_t>(params.ple_head_offsets[h]) + params.ple_head_vocab_sizes[h]);
    }
    return rows;
}

void Qwen4PleHashRows(const Qwen4HyperParams& params, int32_t token, const int32_t* predecessors, int32_t* rows) {
    const uint32_t n_gram = params.ple_ngram_size;
    const int64_t eos = params.ple_eos_token_id;
    int64_t window[kMaxPleNgram] = {};
    window[0] = token;
    bool cut = false;
    for (uint32_t s = 1; s < n_gram; ++s) {
        const int64_t t = cut ? -1 : predecessors[s - 1];
        cut = cut || t < 0 || t == eos;
        window[s] = cut ? eos : t;
    }
    for (uint32_t n = 2; n <= n_gram; ++n) {
        uint64_t mixed = static_cast<uint64_t>(window[0]) * params.ple_layer_multipliers[0];
        for (uint32_t j = 1; j < n; ++j) {
            mixed ^= static_cast<uint64_t>(window[j]) * params.ple_layer_multipliers[j];
        }
        const uint32_t base = (n - 2) * params.ple_heads_per_ngram;
        for (uint32_t g = 0; g < params.ple_heads_per_ngram; ++g) {
            const uint32_t h = base + g;
            rows[h] = static_cast<int32_t>(mixed % params.ple_head_vocab_sizes[h] + params.ple_head_offsets[h]);
        }
    }
}

}  // namespace densecore::models
