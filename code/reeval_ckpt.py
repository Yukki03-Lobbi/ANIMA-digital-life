# -*- coding: utf-8 -*-
"""Re-evaluate a saved ladder checkpoint with the passage REMOVED from the probe.

Why: the probe prefix is `passage + question`, so `direct` measures "can it find
the fact in the passage", not "is the fact in the weights". At 1.7B that reading
reaches 0.9103, which makes the distinction urgent rather than academic.

`--nc` only changes the probe construction, never the training rows, so this is a
pure re-measurement: no retraining, and the adapter is the same one the ladder
scored. Each run here therefore costs eval time only.

Usage: python _eval_ckpt.py <model> <ckpt> <dtype> [entities] [steps]
"""
import io
import json
import os
import sys

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

os.environ["E32_DTYPE"] = sys.argv[3] if len(sys.argv) > 3 else "bf16"

import e32_gen as E

model = sys.argv[1]
ckpt = sys.argv[2]
entities = sys.argv[4] if len(sys.argv) > 4 else "both"
steps = int(sys.argv[5]) if len(sys.argv) > 5 else 3000

# Resuming at `steps` means the training loop body never executes: the run goes
# straight to the POST evals. --nc then removes the passage from every probe.
os.environ["E32_RESUME"] = ckpt
os.environ["E32_CKPT_EVERY"] = "0"

sys.argv = ["e32_gen.py",
            "--model", model,
            "--steps", str(steps),
            "--p2", "--comp-surface", "--n-demo", "12",
            "--eval-entities", entities,
            "--kinds", "direct,p2",
            "--no-context"]

print("=== re-eval without passage: %s from %s" % (os.path.basename(model),
                                                   os.path.basename(ckpt)), flush=True)
E.main()
