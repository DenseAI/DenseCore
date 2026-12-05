"""Compare a candidate engine's logits with the HF reference.

usage: python -I compare_logits.py REF.npz CANDIDATE_DIR [--tol 2e-3]

CANDIDATE_DIR holds <prompt>.<mode>.logits files: float32 [n_tokens, n_vocab]
row-major, as written by llama_logits_dump (llama.cpp) or DenseCore's dumper.
Exits non-zero if any compared position exceeds the tolerance or loses argmax
agreement before the prompt's first numerically ambiguous position.
"""
import argparse
import glob
import os
import sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("ref")
ap.add_argument("cand_dir")
ap.add_argument("--tol", type=float, default=2e-3)
args = ap.parse_args()
ref = np.load(args.ref)
ok = True
for path in sorted(glob.glob(os.path.join(args.cand_dir, "*.logits"))):
    name, mode = os.path.basename(path).split(".")[:2]
    hf = ref[name + "_logits"]
    n, vocab = hf.shape
    cand = np.fromfile(path, dtype=np.float32)
    if cand.size != n * vocab:
        print(f"{name:8s} {mode:6s} SIZE MISMATCH {cand.size} != {n}x{vocab}")
        ok = False
        continue
    cand = cand.reshape(n, vocab)
    amb = int(ref[name + "_ambiguous_from"])
    upto = min(n, amb)
    diff = np.abs(cand[:upto] - hf[:upto]).max(axis=1) if upto else np.zeros(0)
    agree = (cand[:upto].argmax(1) == hf[:upto].argmax(1)).mean() if upto else 1.0
    worst = float(diff.max()) if upto else 0.0
    passed = worst <= args.tol and agree == 1.0
    ok &= passed
    print(f"{name:8s} {mode:6s} compared={upto}/{n} max_abs={worst:.3e} argmax_agree={agree:.3f} "
          f"{'PASS' if passed else 'FAIL'}")
sys.exit(0 if ok else 1)
