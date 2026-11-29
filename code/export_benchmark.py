# -*- coding: utf-8 -*-
"""Export the phase-1 benchmark worlds and probe sets as plain JSONL.

The worlds are generated deterministically from the split seed, so this script is
a serialiser rather than a generator: run it and you get exactly the worlds the
paper's numbers were measured on.

Outputs (into the directory given as argv[1]):

    worlds.jsonl   one row per world: vocabulary, fact table, derived maps, passage
    probes.jsonl   one row per (world, entity, probe kind)
    stats.json     counts and the constants that produced them

Split vocabulary, per world (50 entities):

    held   12  never trained, never probed; style control for the passage
    demo   12  in the passage WITH the composition surface sentence, and trained
    probe  26  facts appear in the passage, composition surface never appears

    probes on demo + probe = 38 per world = 456 total   (protocol A)
    probes on probe only   = 26 per world = 312 total   (protocol B)

Usage:
    python export_benchmark.py ../../benchmark
"""
import importlib.util
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def make_candidates(rng, pool, gold, k=5):
    """4 distractors from the same pool as gold, shuffled into k slots."""
    others = [x for x in pool if x != gold]
    rng.shuffle(others)
    cand = others[:k - 1] + [gold]
    rng.shuffle(cand)
    return cand, cand.index(gold)


def main(out_dir):
    from transformers import AutoTokenizer

    g = _load("g32", "e32_gen.py")
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    worlds = g.build_worlds(tok)
    std = random.Random(g.SPLIT_SEED)

    for w in worlds:
        order = list(range(g.N_ENT_W))
        std.shuffle(order)
        w["held"] = order[:g.N_HELD]
        w["tr"] = order[g.N_HELD:]
        w["demo"] = w["tr"][:12]
        w["probe"] = w["tr"][12:]
        comp_e = [w["ents"][i] for i in w["demo"]]
        passage, lines = g.build_passage(
            w, random.Random(g.SPLIT_SEED + w["wi"]),
            comp_surface=True, comp_entities=comp_e)
        w["passage"] = passage
        w["passage_lines"] = lines
        w["ntok"] = len(tok(passage)["input_ids"])

    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(out_dir, "worlds.jsonl"), "w", encoding="utf-8") as f:
        for w in worlds:
            row = {
                "world": w["wi"],
                "n_entities": g.N_ENT_W,
                "n_levels": g.N_LEVEL,
                "entities": w["ents"],
                "classes": w["cls"],
                "roles": w["roles"],
                "deep": w["deep"],
                "facts": w["facts"],
                "role_to_cls": w["role_to_cls"],
                "cls_to_deep": w["cls_to_deep"],
                "held": [w["ents"][i] for i in w["held"]],
                "demo": [w["ents"][i] for i in w["demo"]],
                "probe": [w["ents"][i] for i in w["probe"]],
                "passage": w["passage"],
                "passage_lines": w["passage_lines"],
                "passage_tokens": w["ntok"],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    n = {"demo": 0, "probe": 0, "held": 0}
    by_kind = {}
    with open(os.path.join(out_dir, "probes.jsonl"), "w", encoding="utf-8") as f:
        for w in worlds:
            for split, idxs in (("demo", w["demo"]), ("probe", w["probe"]), ("held", w["held"])):
                for ei in idxs:
                    e = w["ents"][ei]
                    fct = w["facts"][e]
                    for kind, prompt, gold, pool in g.probes_for(w, ei, with_p2=True):
                        if split == "held" and kind in ("onehop", "twohop", "p2"):
                            continue          # held entities were never probed on chains
                        rng = random.Random(g.SPLIT_SEED * 7 + w["wi"] * 100003 + ei * 17 + len(kind))
                        cand, gi = make_candidates(rng, list(pool), gold)
                        row = {
                            "id": "w%02d.%s.%s" % (w["wi"], e, kind),
                            "world": w["wi"],
                            "entity": e,
                            "split": split,
                            "kind": kind,
                            "prompt": prompt,
                            "gold": gold,
                            "candidates": cand,
                            "gold_index": gi,
                            "chance": 1.0 / len(cand),
                            "saw_composition_surface": (split == "demo"),
                        }
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        n[split] += 1
                        by_kind[kind] = by_kind.get(kind, 0) + 1

    stats = {
        "split_seed": g.SPLIT_SEED,
        "worlds": len(worlds),
        "entities_per_world": g.N_ENT_W,
        "levels_per_world": g.N_LEVEL,
        "candidates": g.K_CAND,
        "chance": 1.0 / g.K_CAND,
        "scheme": {"held": g.N_HELD, "demo": 12, "probe": g.N_ENT_W - g.N_HELD - 12},
        "probe_rows_by_split": n,
        "probe_rows_by_kind": by_kind,
        "protocol_A_rows": n["demo"] + n["probe"],
        "protocol_B_rows": n["probe"],
        "passage_tokens_total": sum(w["ntok"] for w in worlds),
    }
    with open(os.path.join(out_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "benchmark")
