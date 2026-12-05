# Qwen4 parity harness

Logit parity for the Qwen4 (GGUF `qwen4exp`) path against the HF transformers
reference, with llama.cpp as a second, independent implementation. It runs on a
tiny random checkpoint, so it needs neither the 35 GB release nor a GPU.

```bash
# 1. tiny HF checkpoint (needs transformers >= 5.26 with qwen4_moe, and
#    Qwen/Qwen4-35B-A3B tokenizer-compat/ for the real 248k vocabulary)
python -I make_tiny_qwen4.py $WORK/hf $WORK/tokenizer-compat
# 2. GGUF via llama.cpp (MTP weights are not produced by the random init)
python $LLAMA/convert_hf_to_gguf.py $WORK/hf --outtype f32 --no-mtp --outfile $WORK/tiny-f32.gguf
# 3. HF reference logits + ambiguity positions
python -I hf_reference.py $WORK/hf $WORK/tokenizer-compat/tokenizer.json $WORK/hf_ref.npz
# 4. llama.cpp logits (batch prefill and token-by-token decode)
g++ -O2 -std=c++17 -I$LLAMA/include -I$LLAMA/ggml/include llama_logits_dump.cpp \
    -L$LLAMA/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$LLAMA/build/bin -o llama_logits_dump
for p in short long eos_mid; do for m in batch step; do
  ./llama_logits_dump $WORK/tiny-f32.gguf $WORK/$p.ids $WORK/lcpp/$p.$m.logits $m; done; done
python -I compare_logits.py $WORK/hf_ref.npz $WORK/lcpp
```

`<prompt>.ids` files are the int32 token ids stored in `hf_ref.npz`.

`llama_logits_dump` can also dump intermediate tensors with
`QDUMP=<tensor-name-prefix>`: selected attention cells per row, or raw tensors
with `QDUMP_DIR=<dir>` (e.g. `QDUMP=l_last` for per-layer residual streams).

Why parity stops at `ambiguous_from`: a MoE router or QSA block selection whose
k-th and (k+1)-th candidates differ by less than 1e-5 can flip under small
upstream float differences (the fixture's `long` prompt has a 1.6e-6 router gap
at position 18, where llama.cpp and HF pick different experts). The reference itself breaks exact ties arbitrarily
(`torch.topk`), and a flipped choice propagates through the Gated DeltaNet
state to every later position.
