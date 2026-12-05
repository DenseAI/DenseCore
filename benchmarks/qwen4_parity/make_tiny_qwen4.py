"""Build a tiny random Qwen4 (qwen4_moe) HF checkpoint for parity tests.

usage: python -I make_tiny_qwen4.py OUT_DIR TOKENIZER_COMPAT_DIR

The text model mirrors the Qwen4-35B-A3B structure at toy sizes: 3:1 Gated
DeltaNet / QSA schedule, 4 hyper-connection streams, one PLE layer, MoE with a
shared expert, and an MTP head. 16 indexer heads keep QSA block scores away from
exact ReLU-zero ties, which the reference itself breaks arbitrarily (torch.topk).
TOKENIZER_COMPAT_DIR is Qwen/Qwen4-35B-A3B's tokenizer-compat/ folder.
"""

import json, math, os, shutil, sys
import numpy as np
import torch
from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration
from tokenizers import Tokenizer

out_dir, tok_dir = sys.argv[1], sys.argv[2]
torch.manual_seed(1234)
text = dict(
    vocab_size=248320, hidden_size=64, num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
    linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2,
    linear_num_value_heads=4, moe_intermediate_size=32, shared_expert_intermediate_size=32, num_experts=8,
    num_experts_per_tok=2, hc_count=4, hc_lowrank=16, ple_layer_ids=[2], ple_embed_dim=64, ple_conv_kernel_size=4,
    ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=1000, make_ngram_vocab_size_divisible_by=128,
    split_ngram_parts=2, indexer_n_heads=16, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=8,
    indexer_compress_ratio=4, output_gate_type="sigmoid", num_mtp_layers=1, mtp_layer_types=["full_attention"],
    rope_parameters={"rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25,
                     "mrope_section": [2, 1, 1], "mrope_interleaved": True},
    rms_norm_eps=1e-6, eos_token_id=248044, bos_token_id=248044, max_position_embeddings=4096,
    layer_types=["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 3 + ["full_attention"],
)
vision = dict(depth=2, hidden_size=32, num_heads=2, intermediate_size=64, out_hidden_size=64, patch_size=16,
              spatial_merge_size=2, temporal_patch_size=2, num_position_embeddings=64)
cfg = Qwen4MoeConfig(text_config=text, vision_config=vision)
model = Qwen4MoeForConditionalGeneration(cfg).eval()

# Randomize every parameter, including norms (HF stores 1+w style zeros) and
# SSM scalars, so a missed fold or swapped tensor changes the output.
with torch.no_grad():
    for name, p in model.named_parameters():
        if p.ndim >= 2:
            p.normal_(0.0, 0.08)
        elif "A_log" in name:
            p.uniform_(-1.0, 0.5)
        else:
            p.normal_(0.0, 0.15)
model.save_pretrained(out_dir, safe_serialization=True)
os.makedirs(os.path.join(out_dir, "tokenizer-compat"), exist_ok=True)
for f in os.listdir(tok_dir):
    shutil.copy(os.path.join(tok_dir, f), os.path.join(out_dir, "tokenizer-compat", f))
# The llama.cpp converter reads the MTP depth from this legacy key.
cfg_path = os.path.join(out_dir, "config.json")
cfg_json = json.load(open(cfg_path))
cfg_json["text_config"]["mtp_num_hidden_layers"] = 1
json.dump(cfg_json, open(cfg_path, "w"), indent=2)
json.dump({"bos_token_id": 248044, "eos_token_id": [248046, 248044], "pad_token_id": 248044},
          open(os.path.join(out_dir, "generation_config.json"), "w"))
print("saved", sum(p.numel() for p in model.parameters()), "params")
