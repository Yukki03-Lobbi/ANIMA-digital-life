# -*- coding: utf-8 -*-
"""Convert an ANIMA training checkpoint (.pt) into a portable delta file.

The checkpoint written by e32_gen.py / e30b_gen.py holds, per adapted module,
the frozen base weight plus the trained delta. This script drops the frozen base
(it can be re-downloaded from the Hub) and writes the delta alone, in fp32,
together with a small config describing how to apply it.

Usage:
    python export_ckpt.py ck_....pt out_dir/

Output:
    out_dir/adapter_model.safetensors   keys: layers.<i>.<module>.dW
    out_dir/adapter_config.json
"""
import json
import os
import sys

import torch
from safetensors.torch import save_file

MODULES_ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
MODULES_MLP = ("up_proj", "down_proj", "gate_proj")   # order fixed by build_adapter()


def main(ckpt_path, out_dir):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = ck.get("meta", {}) or {}
    mods = ck["mods"]
    n_layers = int(meta.get("layers", 8))
    n_mods = 4 + 3
    if len(mods) != n_layers * n_mods:
        raise SystemExit("unexpected module count: %d" % len(mods))

    total_layers = None
    tensors, layer_indices, modules = {}, [], []
    k = 0
    for li in range(n_layers):
        for sub, names in (("self_attn", MODULES_ATTN), ("mlp", MODULES_MLP)):
            for name in names:
                sd = mods[k]
                k += 1
                dw = sd["dW"]
                if dw is None:
                    raise SystemExit("ridge adapter (rank) not supported by this exporter")
                if li == 0 and name == names[0]:
                    modules.append(sub + "." + name)
                elif sub + "." + name not in modules:
                    modules.append(sub + "." + name)
                # base weights carry no information beyond the public base model
                tensors["layers.%02d.%s.%s.dW" % (li, sub, name)] = dw.to(torch.float32).contiguous()

    cfg = {
        "format": "anima-mvo-delta-v1",
        "base_model": meta.get("model", "HuggingFaceTB/SmolLM2-135M"),
        "n_adapted_layers": n_layers,
        "layer_indices": list(range(-n_layers, 0)),
        "modules": modules,
        "apply": "W_base + dW",
        "dtype": "float32",
        "training": {k2: v for k2, v in meta.items() if k2 != "model"},
        "source_step": ck.get("step"),
    }

    os.makedirs(out_dir, exist_ok=True)
    save_file(tensors, os.path.join(out_dir, "adapter_model.safetensors"))
    with open(os.path.join(out_dir, "adapter_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    n_param = sum(v.numel() for v in tensors.values())
    print("wrote %d tensors, %d parameters (%.1f MB)" % (len(tensors), n_param, n_param * 4 / 1e6))
    print("base:", cfg["base_model"], "| layers:", n_layers, "| step:", cfg["source_step"])


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
