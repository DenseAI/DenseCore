
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"
static const char* g_prefix = nullptr;
static bool cb_eval(struct ggml_tensor* t, bool ask, void*) {
    if (!g_prefix)
        return false;
    const bool match = std::strncmp(t->name, g_prefix, std::strlen(g_prefix)) == 0;
    if (ask)
        return match;
    if (!match)
        return true;
    if (const char* dir = std::getenv("QDUMP_DIR")) {
        std::vector<uint8_t> raw(ggml_nbytes(t));
        ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
        std::string p = std::string(dir) + "/" + t->name + ".bin";
        FILE* fo = std::fopen(p.c_str(), "wb");
        std::fwrite(raw.data(), 1, raw.size(), fo);
        std::fclose(fo);
        std::fprintf(stderr, "RAW %s %s [%lld,%lld,%lld,%lld]\n", t->name, ggml_type_name(t->type),
                     (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2],
                     (long long)t->ne[3]);
        return true;
    }
    const int64_t n0 = t->ne[0], n1 = t->ne[1];
    std::vector<uint8_t> buf(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
    std::fprintf(stderr, "TENSOR %s type=%s ne=[%lld,%lld,%lld]\n", t->name,
                 ggml_type_name(t->type), (long long)n0, (long long)n1, (long long)t->ne[2]);
    for (int64_t r = 0; r < n1 * t->ne[2]; ++r) {
        std::string line;
        for (int64_t c = 0; c < n0; ++c) {
            float v;
            if (t->type == GGML_TYPE_F16)
                v = ggml_fp16_to_fp32(((ggml_fp16_t*)buf.data())[r * n0 + c]);
            else if (t->type == GGML_TYPE_F32)
                v = ((float*)buf.data())[r * n0 + c];
            else if (t->type == GGML_TYPE_I32)
                v = (float)((int32_t*)buf.data())[r * n0 + c];
            else
                continue;
            if (t->type == GGML_TYPE_I32) {
                line += std::to_string((int)v) + " ";
            } else if (v == 0.0f) {
                line += std::to_string(c) + " ";
            }
        }
        std::fprintf(stderr, "  row %lld: %s\n", (long long)r, line.c_str());
    }
    return true;
}
// usage: llama_logits_dump model.gguf ids.bin out.bin [batch|step]
int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage\n");
        return 2;
    }
    const bool step = argc > 4 && std::strcmp(argv[4], "step") == 0;
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        std::fprintf(stderr, "load failed\n");
        return 1;
    }
    llama_context_params cp = llama_context_default_params();
    g_prefix = std::getenv("QDUMP");
    if (g_prefix) {
        cp.cb_eval = cb_eval;
        cp.cb_eval_user_data = nullptr;
    }
    cp.n_ctx = 512;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_threads = 4;
    cp.n_threads_batch = 4;
    llama_context* ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        std::fprintf(stderr, "ctx failed\n");
        return 1;
    }
    FILE* f = std::fopen(argv[2], "rb");
    std::vector<int32_t> ids;
    int32_t v;
    while (std::fread(&v, 4, 1, f) == 1)
        ids.push_back(v);
    std::fclose(f);
    const int n = (int)ids.size();
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<float> out((size_t)n * n_vocab);
    if (!step) {
        llama_batch b = llama_batch_init(n, 0, 1);
        for (int i = 0; i < n; ++i) {
            b.token[i] = ids[i];
            b.pos[i] = i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = 1;
        }
        b.n_tokens = n;
        if (llama_decode(ctx, b) != 0) {
            std::fprintf(stderr, "decode failed\n");
            return 1;
        }
        for (int i = 0; i < n; ++i)
            std::memcpy(&out[(size_t)i * n_vocab], llama_get_logits_ith(ctx, i), n_vocab * 4);
        llama_batch_free(b);
    } else {
        llama_batch b = llama_batch_init(1, 0, 1);
        for (int i = 0; i < n; ++i) {
            b.token[0] = ids[i];
            b.pos[0] = i;
            b.n_seq_id[0] = 1;
            b.seq_id[0][0] = 0;
            b.logits[0] = 1;
            b.n_tokens = 1;
            if (llama_decode(ctx, b) != 0) {
                std::fprintf(stderr, "decode failed at %d\n", i);
                return 1;
            }
            std::memcpy(&out[(size_t)i * n_vocab], llama_get_logits_ith(ctx, 0), n_vocab * 4);
        }
        llama_batch_free(b);
    }
    FILE* o = std::fopen(argv[3], "wb");
    std::fwrite(out.data(), 4, out.size(), o);
    std::fclose(o);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}