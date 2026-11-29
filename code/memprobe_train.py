# -*- coding: utf-8 -*-
"""Does one *training* step fit on this card at 1.7B?

The full ladder run spends 5 h training before it can tell us, and an OOM at
step 3 wastes all of it. This loads the same model, the same adapter, and the
same sequence length, then takes real optimiser steps and reports the peak.

Usage: python _memtest_train.py <model> <dtype> <seq_len> [n_layers] [n_steps]
"""
import os
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from e32_gen import build_adapter, MAXLEN

model_name = sys.argv[1]
dtype_name = sys.argv[2] if len(sys.argv) > 2 else "bf16"
seq_len = int(sys.argv[3]) if len(sys.argv) > 3 else MAXLEN - 12
n_layers = int(sys.argv[4]) if len(sys.argv) > 4 else 8
n_steps = int(sys.argv[5]) if len(sys.argv) > 5 else 3

dt = {"bf16": torch.bfloat16, "fp32": torch.float32, "fp16": torch.float16}[dtype_name]
dev = "cuda"

torch.cuda.reset_peak_memory_stats()
t0 = time.time()
tok = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dt).to(dev)
for p in model.parameters():
    p.requires_grad_(False)
mods = build_adapter(model, n_layers, None)
params = [p for m in mods for p in m.params()]
for p in params:
    p.requires_grad_(True)
n_adapt = sum(p.numel() for p in params)
opt = torch.optim.SGD(params, lr=3e-4)
print("model=%s dtype=%s layers=%d adapter=%d params (%.2f GiB fp32)"
      % (os.path.basename(model_name), dtype_name, n_layers, n_adapt,
         n_adapt * 4 / 2 ** 30), flush=True)
print("after build: %.0f MiB reserved, %.0f MiB allocated"
      % (torch.cuda.memory_reserved() / 2 ** 20,
         torch.cuda.memory_allocated() / 2 ** 20), flush=True)

ids_pool = torch.randint(1000, 30000, (1, seq_len), device=dev)
tgt = torch.randint(1000, 30000, (1, 8), device=dev)

model.train()
for step in range(1, n_steps + 1):
    ids = torch.cat([ids_pool, tgt], dim=1)
    labels = torch.cat([torch.full_like(ids_pool, -100), tgt], dim=1)
    try:
        opt.zero_grad(set_to_none=True)
        loss = model(input_ids=ids, labels=labels).loss
        loss.backward()
        opt.step()
    except torch.cuda.OutOfMemoryError as e:
        print("OOM at step %d: %s" % (step, str(e).splitlines()[0]), flush=True)
        print("PEAK %.0f MiB" % (torch.cuda.max_memory_allocated() / 2 ** 20), flush=True)
        raise SystemExit(3)
    if step == 1 or step == n_steps:
        print("step %d loss=%.4f  peak=%.0f MiB  reserved=%.0f MiB  (%.1fs total)"
              % (step, float(loss), torch.cuda.max_memory_allocated() / 2 ** 20,
                 torch.cuda.memory_reserved() / 2 ** 20, time.time() - t0),
              flush=True)

dt_step = (time.time() - t0) / n_steps
print("FIT: peak %.0f MiB of 8188 MiB" % (torch.cuda.max_memory_allocated() / 2 ** 20))
print("=> 3000 steps would take about %.1f h" % (dt_step * 3000 / 3600))
