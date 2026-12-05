"""HF transformers reference logits for the tiny Qwen4 checkpoint.

usage: python -I hf_reference.py HF_DIR TOKENIZER_JSON OUT.npz

Besides logits, records for every prompt the first position whose result is
numerically ambiguous: a MoE router whose k-th and (k+1)-th probabilities, or a
QSA indexer whose k-th and (k+1)-th block scores, differ by less than
AMBIGUITY_GAP. Implementations that agree to ~1e-5 can legitimately pick
different experts/blocks there, and the difference then propagates through the
linear-attention state, so parity is only enforced before that position.
"""
import sys
import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import Qwen4MoeForConditionalGeneration
from transformers.models.qwen4_moe import modeling_qwen4_moe as M

# Larger than the upstream float deviation observed between HF, llama.cpp and
# DenseCore f32 runs (<= ~1e-6 in router probabilities on this fixture).
AMBIGUITY_GAP = 1e-5
EOS = 248044

hf_dir, tok_json, out = sys.argv[1], sys.argv[2], sys.argv[3]
tok = Tokenizer.from_file(tok_json)
long_ids = tok.encode("The quick brown fox jumps over the lazy dog. " * 4, add_special_tokens=False).ids
prompts = {
    "short": tok.encode("<|im_start|>user\nHello there<|im_end|>\n", add_special_tokens=False).ids,
    "long": long_ids,
    "eos_mid": long_ids[:10] + [EOS] + long_ids[10:20],
}
model = Qwen4MoeForConditionalGeneration.from_pretrained(hf_dir, torch_dtype=torch.float32).eval()
text_cfg = model.config.text_config
captured = []
orig_select = M.select_compression_indices

def capture_select(scores, attention_mask, budget, group_size, include_tail=True):
    captured.append((scores.detach().clone(), budget // group_size))
    return orig_select(scores, attention_mask, budget, group_size, include_tail)

M.select_compression_indices = capture_select

def first_ambiguous(router_logits, n):
    first = n
    k = text_cfg.num_experts_per_tok
    for rl in router_logits:
        probs = rl.reshape(n, -1).softmax(-1)
        top = probs.sort(-1, descending=True).values
        gap = (top[:, k - 1] - top[:, k]).numpy()
        hits = np.nonzero(gap < AMBIGUITY_GAP)[0]
        if hits.size:
            first = min(first, int(hits[0]))
    for scores, k_groups in captured:
        s = scores[0].numpy()
        for p in range(n):
            valid = (p + 1) // text_cfg.indexer_compress_ratio
            if valid <= k_groups:
                continue
            row = np.sort(s[p, :valid])[::-1]
            if row[k_groups - 1] - row[k_groups] < AMBIGUITY_GAP:
                first = min(first, p)
                break
    return first

res = {}
with torch.no_grad():
    for name, ids in prompts.items():
        captured.clear()
        o = model(input_ids=torch.tensor([ids]), use_cache=False, output_router_logits=True)
        amb = first_ambiguous(o.router_logits, len(ids))
        res[name + "_ids"] = np.array(ids, dtype=np.int32)
        res[name + "_logits"] = o.logits[0].float().numpy()
        res[name + "_ambiguous_from"] = np.array(amb, dtype=np.int32)
        print(f"{name}: tokens={len(ids)} ambiguous_from={amb}")
np.savez(out, **res)
