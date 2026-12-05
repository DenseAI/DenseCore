// Qwen4 (GGUF arch qwen4exp) loader, metadata and hash tests.
//
// The synthetic GGUFs mirror the published Qwen4-35B-A3B layout at toy sizes:
// hyper-connection tensors on every layer, merged attn_qkv_gate/ssm_beta_alpha
// on linear-attention layers, QSA indexer tensors on attention layers, one PLE
// layer with its hashed table, and a trailing NextN/MTP block.

#include <gtest/gtest.h>

#include <ggml.h>
#include <gguf.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

#include "densecore/models/model_descriptor.h"
#include "densecore/models/model_loader.h"
#include "densecore/models/qwen4_metadata.h"
#include "densecore/runtime/inference.h"

namespace {

using densecore::models::Qwen4PleHashRows;

class TempPath {
public:
    TempPath() {
        std::array<char, 64> tmpl{};
        std::snprintf(tmpl.data(), tmpl.size(), "/tmp/densecore_qwen4_XXXXXX.gguf");
        const int fd = mkstemps(tmpl.data(), 5);
        EXPECT_NE(fd, -1);
        if (fd != -1) close(fd);
        path_ = tmpl.data();
    }
    ~TempPath() {
        if (!path_.empty()) std::remove(path_.c_str());
    }
    const std::string& path() const { return path_; }

private:
    std::string path_;
};

// Toy dimensions. hc_dim = kHc * kEmbd; conv channels = inner + 2 * groups * state.
constexpr int kVocab = 8;
constexpr int kEmbd = 8;
constexpr int kHc = 2;
constexpr int kHcDim = kHc * kEmbd;
constexpr int kLowRank = 4;
constexpr int kHeads = 2;
constexpr int kKvHeads = 1;
constexpr int kHeadDim = 4;
constexpr int kSsmInner = 8;
constexpr int kSsmVHeads = 2;
constexpr int kSsmState = 2;
constexpr int kSsmGroups = 1;
constexpr int kSsmConvCh = kSsmInner + 2 * kSsmGroups * kSsmState;
constexpr int kIdxHeads = 2;
constexpr int kIdxDim = 4;
constexpr int kExperts = 4;
constexpr int kExpertFf = 4;
constexpr int kPleDim = 4;
constexpr int kTrunk = 4;  // 3 linear-attention layers + 1 QSA layer

struct FixtureOptions {
    bool test_profile_flag = true;
    bool include_hc_count = true;
    bool ple_on_attention_layer = false;
    bool compress_ratio_on_ssm_layer = false;
    bool include_mtp_block = true;
    bool include_output_norm = false;
    bool ple_table_too_small = false;
    bool merged_qkv_gate = true;
};

class GgufWriter {
public:
    GgufWriter() : ctx_(gguf_init_empty()) {}
    ~GgufWriter() { gguf_free(ctx_); }
    gguf_context* ctx() { return ctx_; }

    void Tensor(const std::string& name, std::vector<int64_t> ne, float fill = 0.01f) {
        int64_t n = 1;
        for (int64_t d : ne) n *= d;
        storage_.emplace_back(static_cast<size_t>(n), fill);
        ggml_init_params params{/*.mem_size=*/4096, /*.mem_buffer=*/nullptr, /*.no_alloc=*/true};
        ggml_context* tctx = ggml_init(params);
        ggml_tensor* t = nullptr;
        switch (ne.size()) {
        case 1: t = ggml_new_tensor_1d(tctx, GGML_TYPE_F32, ne[0]); break;
        case 2: t = ggml_new_tensor_2d(tctx, GGML_TYPE_F32, ne[0], ne[1]); break;
        default: t = ggml_new_tensor_3d(tctx, GGML_TYPE_F32, ne[0], ne[1], ne[2]); break;
        }
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(ctx_, t);
        gguf_set_tensor_data(ctx_, name.c_str(), storage_.back().data());
        ggml_free(tctx);
    }

    bool Write(const std::string& path) { return gguf_write_to_file(ctx_, path.c_str(), false); }

private:
    gguf_context* ctx_;
    std::deque<std::vector<float>> storage_;
};

void SetMetadata(gguf_context* ctx, const FixtureOptions& opt) {
    const std::string p = "qwen4exp.";
    const int block_count = kTrunk + (opt.include_mtp_block ? 1 : 0);
    gguf_set_val_str(ctx, "general.architecture", "qwen4exp");
    gguf_set_val_str(ctx, "general.name", "Qwen4-35B-A3B");
    gguf_set_val_u32(ctx, (p + "vocab_size").c_str(), kVocab);
    gguf_set_val_u32(ctx, (p + "embedding_length").c_str(), kEmbd);
    gguf_set_val_u32(ctx, (p + "block_count").c_str(), block_count);
    gguf_set_val_u32(ctx, (p + "context_length").c_str(), 64);
    gguf_set_val_u32(ctx, (p + "attention.head_count").c_str(), kHeads);
    gguf_set_val_u32(ctx, (p + "attention.head_count_kv").c_str(), kKvHeads);
    gguf_set_val_u32(ctx, (p + "attention.key_length").c_str(), kHeadDim);
    gguf_set_val_u32(ctx, (p + "attention.value_length").c_str(), kHeadDim);
    gguf_set_val_f32(ctx, (p + "attention.layer_norm_rms_epsilon").c_str(), 1.0e-6f);
    gguf_set_val_f32(ctx, (p + "rope.freq_base").c_str(), 10000000.0f);
    gguf_set_val_u32(ctx, (p + "rope.dimension_count").c_str(), 2);
    static const int32_t sections[] = {1, 1, 0, 0};
    gguf_set_arr_data(ctx, (p + "rope.dimension_sections").c_str(), GGUF_TYPE_INT32, sections, 4);
    gguf_set_val_u32(ctx, (p + "expert_count").c_str(), kExperts);
    gguf_set_val_u32(ctx, (p + "expert_used_count").c_str(), 2);
    gguf_set_val_u32(ctx, (p + "expert_feed_forward_length").c_str(), kExpertFf);
    gguf_set_val_u32(ctx, (p + "expert_shared_feed_forward_length").c_str(), kExpertFf);
    gguf_set_val_u32(ctx, (p + "nextn_predict_layers").c_str(), opt.include_mtp_block ? 1 : 0);
    gguf_set_val_u32(ctx, (p + "ssm.conv_kernel").c_str(), 4);
    gguf_set_val_u32(ctx, (p + "ssm.state_size").c_str(), kSsmState);
    gguf_set_val_u32(ctx, (p + "ssm.group_count").c_str(), kSsmGroups);
    gguf_set_val_u32(ctx, (p + "ssm.time_step_rank").c_str(), kSsmVHeads);
    gguf_set_val_u32(ctx, (p + "ssm.inner_size").c_str(), kSsmInner);
    gguf_set_val_u32(ctx, (p + "full_attention_interval").c_str(), 4);
    std::vector<int8_t> recurrent(block_count, 1);
    recurrent[3] = 0;
    if (opt.include_mtp_block) recurrent[4] = 0;
    gguf_set_arr_data(ctx, (p + "attention.recurrent_layers").c_str(), GGUF_TYPE_BOOL, recurrent.data(),
                      recurrent.size());

    if (opt.include_hc_count) gguf_set_val_u32(ctx, (p + "hyper_connection.count").c_str(), kHc);
    gguf_set_val_u32(ctx, (p + "hyper_connection.low_rank").c_str(), kLowRank);
    gguf_set_val_u32(ctx, (p + "attention.indexer.head_count").c_str(), kIdxHeads);
    gguf_set_val_u32(ctx, (p + "attention.indexer.key_length").c_str(), kIdxDim);
    gguf_set_val_u32(ctx, (p + "attention.indexer.top_k").c_str(), 8);
    std::vector<int32_t> ratios(block_count, 0);
    ratios[3] = 4;
    if (opt.include_mtp_block) ratios[4] = 4;
    if (opt.compress_ratio_on_ssm_layer) ratios[0] = 4;
    gguf_set_arr_data(ctx, (p + "attention.compress_ratios").c_str(), GGUF_TYPE_INT32, ratios.data(), ratios.size());

    const int32_t ple_layer[] = {opt.ple_on_attention_layer ? 3 : 1};
    gguf_set_arr_data(ctx, (p + "ple.layers").c_str(), GGUF_TYPE_INT32, ple_layer, 1);
    gguf_set_val_u32(ctx, (p + "ple.ngram_size").c_str(), 3);
    gguf_set_val_u32(ctx, (p + "ple.heads_per_ngram").c_str(), 2);
    gguf_set_val_u32(ctx, (p + "ple.conv_kernel").c_str(), 4);
    gguf_set_val_u32(ctx, (p + "ple.eos_token_id").c_str(), 2);
    gguf_set_val_u32(ctx, (p + "embedding_length_per_layer_input").c_str(), kPleDim);
    static const uint64_t multipliers[] = {23703573157769ull, 20109073645365ull, 8052911324071ull};
    static const uint64_t offsets[] = {0, 5, 10, 15};
    static const uint64_t vocab[] = {5, 5, 5, 5};
    gguf_set_arr_data(ctx, (p + "ple.layer_multipliers").c_str(), GGUF_TYPE_UINT64, multipliers, 3);
    gguf_set_arr_data(ctx, (p + "ple.head_offsets").c_str(), GGUF_TYPE_UINT64, offsets, 4);
    gguf_set_arr_data(ctx, (p + "ple.head_vocab_sizes").c_str(), GGUF_TYPE_UINT64, vocab, 4);

    if (opt.test_profile_flag) gguf_set_val_bool(ctx, "densecore.test.allow_small_qwen4_fixture", true);

    static const char* tokens[] = {"<unk>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "hello", "world", "!"};
    static const float scores[] = {-10.0f, 0.0f, 0.0f, 0.0f, 0.0f, 5.0f, 4.0f, 3.0f};
    static const int32_t token_types[] = {2, 3, 3, 3, 3, 1, 1, 1};
    gguf_set_arr_str(ctx, "tokenizer.ggml.tokens", tokens, kVocab);
    gguf_set_arr_data(ctx, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores, kVocab);
    gguf_set_arr_data(ctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types, kVocab);
    gguf_set_val_u32(ctx, "tokenizer.ggml.eos_token_id", 2);
    gguf_set_val_bool(ctx, "tokenizer.ggml.add_bos_token", false);
    gguf_set_val_str(ctx, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(ctx, "tokenizer.ggml.pre", "qwen4");
    gguf_set_val_str(ctx, "tokenizer.chat_template",
                     "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n");
}

void AddBlock(GgufWriter& w, int layer, bool is_ssm, bool is_ple, const FixtureOptions& opt) {
    const std::string b = "blk." + std::to_string(layer) + ".";
    w.Tensor(b + "hc_attn_norm.weight", {kHcDim});
    w.Tensor(b + "hc_attn_down_inject.weight", {kHcDim, kLowRank + kHc});
    w.Tensor(b + "hc_attn_up.weight", {kLowRank, kHcDim});
    w.Tensor(b + "hc_ffn_norm.weight", {kHcDim});
    w.Tensor(b + "hc_ffn_down_inject.weight", {kHcDim, kLowRank + kHc});
    w.Tensor(b + "hc_ffn_up.weight", {kLowRank, kHcDim});
    if (is_ssm) {
        if (opt.merged_qkv_gate) {
            w.Tensor(b + "attn_qkv_gate.weight", {kEmbd, kSsmConvCh + kSsmInner});
        }
        w.Tensor(b + "ssm_beta_alpha.weight", {kEmbd, 2 * kSsmVHeads});
        w.Tensor(b + "ssm_conv1d.weight", {4, kSsmConvCh});
        w.Tensor(b + "ssm_a", {kSsmVHeads}, -1.0f);
        w.Tensor(b + "ssm_dt.bias", {kSsmVHeads});
        w.Tensor(b + "ssm_norm.weight", {kSsmInner / kSsmVHeads}, 1.0f);
        w.Tensor(b + "ssm_out.weight", {kSsmInner, kEmbd});
    } else {
        w.Tensor(b + "attn_q.weight", {kEmbd, 2 * kHeads * kHeadDim});
        w.Tensor(b + "attn_k.weight", {kEmbd, kKvHeads * kHeadDim});
        w.Tensor(b + "attn_v.weight", {kEmbd, kKvHeads * kHeadDim});
        w.Tensor(b + "attn_output.weight", {kHeads * kHeadDim, kEmbd});
        w.Tensor(b + "attn_q_norm.weight", {kHeadDim}, 1.0f);
        w.Tensor(b + "attn_k_norm.weight", {kHeadDim}, 1.0f);
        w.Tensor(b + "indexer.q_proj.weight", {kEmbd, kIdxHeads * kIdxDim});
        w.Tensor(b + "indexer.k_proj.weight", {kEmbd, kIdxDim});
        w.Tensor(b + "indexer.q_norm.weight", {kIdxDim}, 1.0f);
        w.Tensor(b + "indexer.k_norm.weight", {kIdxDim}, 1.0f);
    }
    if (is_ple) {
        w.Tensor(b + "ple_key.weight", {kEmbd, kHcDim});
        w.Tensor(b + "ple_value.weight", {kEmbd, kEmbd});
        w.Tensor(b + "ple_norm_key.weight", {kHcDim}, 1.0f);
        w.Tensor(b + "ple_norm_query.weight", {kHcDim}, 1.0f);
        w.Tensor(b + "ple_norm_conv.weight", {kHcDim}, 1.0f);
        w.Tensor(b + "ple_conv1d.weight", {4, kHcDim});
    }
    w.Tensor(b + "ffn_gate_inp.weight", {kEmbd, kExperts});
    w.Tensor(b + "ffn_gate_inp_shexp.weight", {kEmbd});
    w.Tensor(b + "ffn_gate_exps.weight", {kEmbd, kExpertFf, kExperts});
    w.Tensor(b + "ffn_up_exps.weight", {kEmbd, kExpertFf, kExperts});
    w.Tensor(b + "ffn_down_exps.weight", {kExpertFf, kEmbd, kExperts});
    w.Tensor(b + "ffn_gate_shexp.weight", {kEmbd, kExpertFf});
    w.Tensor(b + "ffn_up_shexp.weight", {kEmbd, kExpertFf});
    w.Tensor(b + "ffn_down_shexp.weight", {kExpertFf, kEmbd});
}

bool WriteQwen4Fixture(const std::string& path, const FixtureOptions& opt = {}) {
    GgufWriter w;
    SetMetadata(w.ctx(), opt);
    w.Tensor("token_embd.weight", {kEmbd, kVocab});
    w.Tensor("output.weight", {kEmbd, kVocab});
    w.Tensor("output_hc_norm.weight", {kHcDim}, 1.0f);
    w.Tensor("output_hc_down.weight", {kHcDim, kLowRank});
    w.Tensor("output_hc_up.weight", {kLowRank, kHcDim});
    if (opt.include_output_norm) w.Tensor("output_norm.weight", {kEmbd}, 1.0f);
    w.Tensor("per_layer_token_embd.weight", {kPleDim, opt.ple_table_too_small ? 19 : 20});
    const int ple_layer = opt.ple_on_attention_layer ? 3 : 1;
    for (int layer = 0; layer < kTrunk; ++layer) {
        AddBlock(w, layer, /*is_ssm=*/layer != 3, /*is_ple=*/layer == ple_layer, opt);
    }
    if (opt.include_mtp_block) {
        AddBlock(w, kTrunk, /*is_ssm=*/false, /*is_ple=*/false, opt);
        const std::string b = "blk." + std::to_string(kTrunk) + ".";
        w.Tensor(b + "nextn.eh_proj.weight", {2 * kEmbd, kEmbd});
        w.Tensor(b + "nextn.enorm.weight", {kEmbd}, 1.0f);
        w.Tensor(b + "nextn.hnorm.weight", {kHcDim}, 1.0f);
    }
    return w.Write(path);
}

std::unique_ptr<TransformerModel> LoadFixture(const FixtureOptions& opt = {}) {
    TempPath tmp;
    EXPECT_TRUE(WriteQwen4Fixture(tmp.path(), opt));
    return std::unique_ptr<TransformerModel>(LoadGGUFModel(tmp.path().c_str()));
}

}  // namespace

TEST(Qwen4DescriptorTest, ResolvesQwen4ExpArchitecture) {
    for (const char* name : {"qwen4exp", "qwen4", "qwen4_moe", "QWEN4EXP"}) {
        const auto resolved = densecore::models::ResolveModelDescriptor(name);
        EXPECT_TRUE(resolved.known) << name;
        EXPECT_EQ(resolved.arch, ModelArch::QWEN4) << name;
        EXPECT_EQ(resolved.variant, ModelVariant::QWEN4) << name;
        EXPECT_TRUE(resolved.arch_flags.is_hybrid_ssm) << name;
        EXPECT_TRUE(resolved.arch_flags.uses_hyper_connections) << name;
    }
    EXPECT_STREQ(densecore::models::ModelVariantName(ModelVariant::QWEN4), "qwen4");
}

TEST(Qwen4DescriptorTest, Qwen4PreTokenizerUsesQwen35UnicodeBpe) {
    // llama.cpp maps tokenizer.ggml.pre=qwen4 to LLAMA_VOCAB_PRE_TYPE_QWEN35; the
    // generic "qwen" match would select the older Qwen2 byte-BPE regex.
    EXPECT_EQ(densecore::models::ResolveTokenizerFamilyFromMetadata("qwen4"),
              densecore::models::TokenizerFamily::QWEN35_UNICODE_BPE);
    EXPECT_TRUE(densecore::models::IsKnownTokenizerModel("qwen4"));
}

TEST(Qwen4PleHashTest, MatchesLlamaCppReferenceRows) {
    // Expected rows come from an independent Python port of
    // llm_graph_input_qwen4exp_ple::set_input (llama.cpp master, 2026-12-05).
    Qwen4HyperParams params;
    params.ple_ngram_size = 3;
    params.ple_heads_per_ngram = 2;
    params.ple_n_heads = 4;
    params.ple_eos_token_id = 248044;
    params.ple_layer_multipliers = {23703573157769ull, 20109073645365ull, 8052911324071ull};
    params.ple_head_offsets = {0, 10000019, 20000098, 30000201};
    params.ple_head_vocab_sizes = {10000019, 10000079, 10000103, 10000121};

    struct Case {
        int32_t token;
        std::array<int32_t, 2> preds;  // nearest predecessor first
        std::array<int32_t, 4> rows;
    };
    const Case cases[] = {
        {1000, {999, 998}, {94330, 12649291, 28264458, 33622624}},
        {1000, {248044, 5}, {4948691, 16669529, 27617003, 32730808}},  // EOS cuts the window
        {7, {-1, -1}, {5567144, 12260308, 22789403, 33748495}},        // sequence start
        {248319, {12, 248044}, {7962010, 10264538, 20252173, 34945255}},
        {248044, {3, 4}, {2800375, 19373795, 20315319, 32638851}},  // the token's own EOS does not cut
    };
    for (const Case& c : cases) {
        std::array<int32_t, 4> rows{};
        Qwen4PleHashRows(params, c.token, c.preds.data(), rows.data());
        EXPECT_EQ(rows, c.rows) << "token " << c.token;
    }
}

TEST(Qwen4ModelLoaderTest, LoadsToyQwen4WithMtpSkippedAndTensorsBound) {
    auto model = LoadFixture();
    ASSERT_NE(model, nullptr);
    EXPECT_EQ(model->arch, ModelArch::QWEN4);
    EXPECT_EQ(model->variant, ModelVariant::QWEN4);
    EXPECT_TRUE(model->arch_flags.is_hybrid_ssm);
    EXPECT_TRUE(model->arch_flags.uses_hyper_connections);
    EXPECT_EQ(model->gguf_declared_layer_count, 5u);
    EXPECT_EQ(model->hparams.n_layer, 4u);
    EXPECT_EQ(model->skipped_mtp_layer_count, 1u);
    EXPECT_EQ(model->hybrid_layer_is_ssm, (std::vector<uint8_t>{1, 1, 1, 0}));
    EXPECT_EQ(model->ssm_layer_states.size(), 3u);

    const auto& q4 = model->qwen4;
    EXPECT_EQ(q4.hc_count, 2u);
    EXPECT_EQ(q4.hc_low_rank, 4u);
    EXPECT_EQ(q4.indexer_compress_ratio, 4u);
    EXPECT_EQ(q4.indexer_top_k, 8u);
    EXPECT_EQ(q4.ple_layer, 1);
    EXPECT_EQ(q4.ple_n_heads, 4u);
    EXPECT_EQ(densecore::models::Qwen4PleRequiredRows(q4), 20u);

    ASSERT_NE(model->qwen4_output_hc_norm, nullptr);
    ASSERT_NE(model->qwen4_ple_token_embeddings, nullptr);
    EXPECT_EQ(model->output_norm, nullptr);

    // Merged projections are split into row views that the Qwen3.5 GDN path consumes.
    const auto& ssm = model->layers[0];
    const ggml_tensor* qkv = ssm.Get(model_keys::kAttnQkvWeight);
    const ggml_tensor* gate = ssm.Get(model_keys::kAttnGate);
    ASSERT_NE(qkv, nullptr);
    ASSERT_NE(gate, nullptr);
    EXPECT_EQ(qkv->ne[1], kSsmConvCh);
    EXPECT_EQ(gate->ne[1], kSsmInner);
    EXPECT_EQ(static_cast<const char*>(gate->data) - static_cast<const char*>(qkv->data),
              static_cast<std::ptrdiff_t>(kSsmConvCh * qkv->nb[1]));
    ASSERT_NE(ssm.Get(model_keys::kSSMBeta), nullptr);
    ASSERT_NE(ssm.Get(model_keys::kSSMAlpha), nullptr);
    EXPECT_EQ(ssm.Get(model_keys::kSSMBeta)->ne[1], kSsmVHeads);
    EXPECT_NE(ssm.Get(model_keys::kSSMBeta), ssm.Get(model_keys::kSSMAlpha));
    EXPECT_NE(model->layers[1].Get(model_keys::kPleKey), nullptr);
    EXPECT_NE(model->layers[3].Get(model_keys::kQsaIndexerQProj), nullptr);
    EXPECT_NE(model->layers[3].Get(model_keys::kHcFfnDownInject), nullptr);
}

TEST(Qwen4ModelLoaderTest, GraphPlanFailsClosedUntilQwen4BuilderExists) {
    auto model = LoadFixture();
    ASSERT_NE(model, nullptr);
    const auto plan = densecore::ResolveTransformerGraphExecutionPlan(model.get());
    EXPECT_EQ(plan.route, densecore::TransformerGraphExecutionRoute::Reject);
    EXPECT_NE(plan.debug_reason.find("qwen4"), std::string::npos);
}

TEST(Qwen4ModelLoaderTest, RejectsUnqualifiedProfileWithoutFixtureFlag) {
    FixtureOptions opt;
    opt.test_profile_flag = false;
    EXPECT_EQ(LoadFixture(opt), nullptr);
}

TEST(Qwen4ModelLoaderTest, RejectsMissingHyperConnectionCount) {
    FixtureOptions opt;
    opt.include_hc_count = false;
    EXPECT_EQ(LoadFixture(opt), nullptr);
}

TEST(Qwen4ModelLoaderTest, RejectsPleOnAttentionLayer) {
    FixtureOptions opt;
    opt.ple_on_attention_layer = true;
    EXPECT_EQ(LoadFixture(opt), nullptr);
}

TEST(Qwen4ModelLoaderTest, RejectsCompressRatioOnLinearAttentionLayer) {
    FixtureOptions opt;
    opt.compress_ratio_on_ssm_layer = true;
    EXPECT_EQ(LoadFixture(opt), nullptr);
}

TEST(Qwen4ModelLoaderTest, RejectsPleTableSmallerThanHashRanges) {
    FixtureOptions opt;
    opt.ple_table_too_small = true;
    EXPECT_EQ(LoadFixture(opt), nullptr);
}

TEST(Qwen4ModelLoaderTest, RejectsStrayOutputNorm) {
    FixtureOptions opt;
    opt.include_output_norm = true;
    EXPECT_EQ(LoadFixture(opt), nullptr);
}

TEST(Qwen4ModelLoaderTest, RejectsMissingLinearAttentionProjection) {
    FixtureOptions opt;
    opt.merged_qkv_gate = false;
    EXPECT_EQ(LoadFixture(opt), nullptr);
}

// Loads a checkpoint produced by the real conversion pipeline
// (benchmarks/qwen4_parity: HF random init -> llama.cpp convert_hf_to_gguf.py).
// Skipped unless DENSECORE_QWEN4_TINY_GGUF points at such a file; it guards the
// loader against layout drift that a hand-written fixture would not catch.
TEST(Qwen4ModelLoaderTest, LoadsConvertedTinyCheckpointWhenProvided) {
    const char* path = std::getenv("DENSECORE_QWEN4_TINY_GGUF");
    if (!path || !*path) {
        GTEST_SKIP() << "set DENSECORE_QWEN4_TINY_GGUF to a converted tiny Qwen4 GGUF";
    }
    std::unique_ptr<TransformerModel> model(LoadGGUFModel(path));
    ASSERT_NE(model, nullptr);
    EXPECT_EQ(model->variant, ModelVariant::QWEN4);
    EXPECT_EQ(model->hparams.n_layer, 8u);
    EXPECT_EQ(model->hybrid_layer_is_ssm, (std::vector<uint8_t>{1, 1, 1, 0, 1, 1, 1, 0}));
    EXPECT_EQ(model->qwen4.hc_count, 4u);
    EXPECT_EQ(model->qwen4.ple_layer, 1);
    EXPECT_EQ(model->qwen4.indexer_compress_ratio, 4u);
    EXPECT_NE(model->qwen4_ple_token_embeddings, nullptr);
    EXPECT_NE(model->layers[0].Get(model_keys::kAttnQkvWeight), nullptr);
    EXPECT_NE(model->layers[3].Get(model_keys::kQsaIndexerKProj), nullptr);
}

TEST(Qwen4ModelLoaderTest, LoadsWithoutMtpBlock) {
    FixtureOptions opt;
    opt.include_mtp_block = false;
    auto model = LoadFixture(opt);
    ASSERT_NE(model, nullptr);
    EXPECT_EQ(model->hparams.n_layer, 4u);
    EXPECT_EQ(model->skipped_mtp_layer_count, 0u);
}
