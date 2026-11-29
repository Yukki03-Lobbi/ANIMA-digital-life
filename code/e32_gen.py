# -*- coding: utf-8 -*-
"""E32 : composition transfer in a world built so the shortcut does not exist.

WHY A SYNTHETIC POOL, AFTER TWO FAILED INSTRUMENTS
--------------------------------------------------
e31 (NLL on KAIST): the style control absorbed 100% of the gain. On trained
entries the gold-answer NLL fell 3.43 nats; on entries that were never trained
it fell 3.52 nats. So the adapter learned the output FORMAT, and the content
reading was zero by construction. UNINTERPRETABLE.

e31b (candidate ranking on KAIST): fixed the format confound but inherited a
data confound. Distractors were filtered to be absent from the passage, while
the gold answer is verbatim present in 100% of mem and gen probes and 79% of
hard_gen probes. So the untrained model already scored 0.66 against chance
0.20 by answering "which of these five strings did I just read". Training
cannot improve a retrieval task by teaching generation, so the reading did not
rise -- and cannot be read as "no generalisation" either.

Both failures share one root: KAIST was built for other questions. Its answers
are copyable. No scorer can rescue that.

WHAT THIS POOL ENSURES, BY CONSTRUCTION
---------------------------------------
A three-level world:   entity X  ->  role M  ->  class C  ->  deep D

    direct   answer sits next to X            (the ONLY training target)
    onehop   X -> M -> C, answer one step away
    twohop   X -> M -> C -> D, answer two steps away

Three properties matter, and all three are guaranteed here rather than hoped for:

  1. EVERY class word appears in the passage, gold and distractor alike.
     Candidate scoring therefore cannot be won by "which string did I read".
     That is exactly the property KAIST lacked (100% of its mem/gen golds are
     verbatim in the passage, so its untrained baseline was 0.66 at chance 0.20;
     here the untrained baseline sits at chance).
  2. The answer is never adjacent to the entity in onehop/twohop.
  3. Passage length is CHECKED against MAXLEN at build time and the run REFUSES
     to start if any fact falls outside the window. The first version of this
     file built a 680-token passage against a 640-token window and silently
     scored probes whose evidence had been truncated away.

MULTIPLE WORLDS
    One world of 50 entities gives only 50 probes per kind, and a 50-probe
    reading has an accuracy floor of 0.14 -- too coarse to see a 0.10 effect.
    So the run uses N_WORLD independent worlds (disjoint vocabularies, separate
    passages), which gives ~N_WORLD*48 probes per kind without ever growing the
    passage past the window.

TRAINING
    Only `direct` facts, as QA pairs with the world's passage as context. Not
    one onehop or twohop question is ever a training target.

        gate 0  absorption:  direct accuracy rises above its floor
        gate 1  composition: onehop rises above the null arm
        gate 2  depth:       twohop rises above the null arm

NULL ARM (`permuted`)
    Identical passages, identical questions, identical format -- but each
    entity is trained to the WRONG class (one no chain in the passage
    supports). Format, length, vocabulary and answer prior are preserved;
    only the content is destroyed.
        content_transfer = delta_real - delta_permuted

USAGE
    python e32_gen.py --arm real --seed 0 --probe-steps 100
    python e32_gen.py --sweep
    python e32_gen.py --summarize
"""
import argparse
import glob
import json
import math
import os
import random
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "home")

# 2026-11-23: checkpoints live beside results so a rerun can resume
def OUT_J(sub):
    return os.path.join(OUT, sub)
MODEL = "HuggingFaceTB/SmolLM2-135M"

N_WORLD = 12          # independent worlds. 4 gave 152 probes/kind and a 0.081
                      # floor, too coarse to resolve the ~0.03 effects the r16
                      # run produced; 12 gives 456 probes/kind and a 0.047 floor.
N_ENT_W = 50          # entities per world
N_HELD = 12           # entities per world never trained (style control)
N_LEVEL = 8           # classes / roles / deep words per world
K_CAND = 5            # chance = 0.20
# 2026-11-22 (E49b)：MAXLEN 可覆盖。组合句式要写进 passage，会让它从 581
# 涨到 ~1100 token，超过 628 的窗口。SmolLM2-135M 支持 2048，所以 640 是项目自选值。
# **一旦改动，该轮结果与 e32 历史数字不可并排（几何不同）——报告必须声明。**
MAXLEN = int(os.environ.get("E32_MAXLEN", "640"))
BATCH_ROWS = int(os.environ.get("E32_BATCH_ROWS", "16"))
# 2026-11-23: eval is forward-only, so it does not need the training batch.
# At 1.7B the eval was 260 batches x ~2.4 min because it inherited batch=1.
EVAL_BATCH = int(os.environ.get("E32_EVAL_BATCH", str(BATCH_ROWS)))
# 2026-11-29: an 11 h training run was killed by a reboot and lost everything
# because the only checkpoint was written AFTER training. Periodic saves make a
# kill cost minutes instead of the whole run; E32_RESUME makes it exact
# (same data order, same adapter, same step).
CKPT_EVERY = int(os.environ.get("E32_CKPT_EVERY", "0"))
# 2026-11-29 (plan B): fp32 1.7B + 537M adapter does not fit an 8 GiB card and
# pages over PCIe. bf16 base + fp32 adapter is the same computation at half the
# weight footprint; the dtype goes into both filenames.
DTYPE = os.environ.get("E32_DTYPE", "fp32").strip().lower() or "fp32"
# 16 rows x 581 tok x 49k vocab fp32 = 6.9 GiB at 64 rows, which OOM'd. But 360M
# is worse: at ~5.6 GB of 8 GB it falls back to shared memory and each batch drops
# to a crawl. E32_BATCH_ROWS=8 is the safe setting for 360M on this card.
ANSWER_PREFIX = "\nAnswer: "
# SPLIT_SEED 决定**世界本身**（passage 内容、实体分配、探针）。
# 2026-11-18 修：原来它是硬编码常量，导致所有 seed 共用同一批世界，
# 报出的 sd 只是“初始化方差”而非“跟世界方差”。
# 现改为可用环境变量覆盖：
#     $env:E32_SPLIT_SEED="20261117"
# 不改时行为与以前逐位相同（默认值未变），不影响历史可比性。
SPLIT_SEED = int(os.environ.get("E32_SPLIT_SEED", "20261116"))

CONS = "bcdfghjklmnprstvwz"
VOW = "aeiou"


def build_name_pool(tok, n):
    """Single-token nonsense names. CVC alone yields only 603 usable names with
    this tokenizer, and 12 worlds x 78 names needs 936, so CVCC is appended.
    Length is mixed within a world, which is fine: candidates for one probe are
    always drawn from the same level, so length cannot signal the answer."""
    pool = []
    for c1 in CONS:
        for v in VOW:
            for c2 in CONS:
                w = c1 + v + c2
                if len(tok(" " + w)["input_ids"]) == 1:
                    pool.append(w)
                    if len(pool) >= n:
                        return pool
    for c1 in CONS:
        for v in VOW:
            for c2 in CONS:
                for c3 in CONS:
                    w = c1 + v + c2 + c3
                    if len(tok(" " + w)["input_ids"]) == 1:
                        pool.append(w)
                        if len(pool) >= n:
                            return pool
    raise SystemExit("REFUSE: pool too small for %d single-token names (%d available)"
                     % (n, len(pool)))


class DeltaW(torch.nn.Module):
    """Full-rank additive adapter (rank=None) or low-rank LoRA-style (rank=r).

    Why rank matters here: the full-rank version gives each target matrix a free
    28M-parameter write surface, which can memorise one binding perfectly and
    generalise not at all. A low-rank write cannot do that -- it must share
    directions across entries -- so if composition is reachable at all, a small
    rank is where it would show up first. This is also the check the founder
    asked for: is the wall the model, or is it our adaptation framework?
    """
    def __init__(self, base, rank=None):
        super().__init__()
        self.base = base
        w = base.weight
        self.rank = rank
        if rank is None:
            self.dW = torch.nn.Parameter(torch.zeros(w.shape, dtype=torch.float32,
                                                     device=w.device))
            self.A = self.B = None
        else:
            out_f, in_f = w.shape
            self.A = torch.nn.Parameter(torch.zeros(rank, in_f, dtype=torch.float32,
                                                    device=w.device))
            self.B = torch.nn.Parameter(torch.zeros(out_f, rank, dtype=torch.float32,
                                                    device=w.device))
            torch.nn.init.normal_(self.A, std=0.02)
            self.dW = None

    def forward(self, x):
        if self.rank is None:
            return self.base(x) + torch.nn.functional.linear(x.float(), self.dW).to(x.dtype)
        # zero-initialised B keeps the adapter an exact no-op at step 0
        delta = (x.float() @ self.A.t()) @ self.B.t()
        return self.base(x) + delta.to(x.dtype)

    def params(self):
        return [self.dW] if self.rank is None else [self.A, self.B]


def build_adapter(model, n_layers=8, rank=None):
    mods = []
    n = len(model.model.layers)
    for i in range(n - n_layers, n):
        L = model.model.layers[i]
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(L.self_attn, name, DeltaW(getattr(L.self_attn, name), rank))
            mods.append(getattr(L.self_attn, name))
        for name in ("up_proj", "down_proj", "gate_proj"):
            setattr(L.mlp, name, DeltaW(getattr(L.mlp, name), rank))
            mods.append(getattr(L.mlp, name))
    return mods


def build_worlds(tok):
    """N_WORLD independent worlds. Each has its own vocabulary and passage."""
    need = N_WORLD * (N_ENT_W + 3 * N_LEVEL + 4)
    names = build_name_pool(tok, need)
    worlds = []
    cursor = 0
    for wi in range(N_WORLD):
        ents = names[cursor:cursor + N_ENT_W]; cursor += N_ENT_W
        cls = names[cursor:cursor + N_LEVEL]; cursor += N_LEVEL
        roles = names[cursor:cursor + N_LEVEL]; cursor += N_LEVEL
        deep = names[cursor:cursor + N_LEVEL]; cursor += N_LEVEL

        facts = {}
        for i, e in enumerate(ents):
            facts[e] = {"C": cls[i % N_LEVEL],
                        "M": roles[(i * 3 + 1) % N_LEVEL],
                        "D": deep[((i * 3 + 1) % N_LEVEL * 5 + 2) % N_LEVEL]}
        role_to_cls = {roles[j]: cls[(j * 3 + 1) % N_LEVEL] for j in range(N_LEVEL)}
        cls_to_deep = {cls[j]: deep[(j * 5 + 2) % N_LEVEL] for j in range(N_LEVEL)}
        worlds.append({"wi": wi, "ents": ents, "cls": cls, "roles": roles, "deep": deep,
                       "facts": facts, "role_to_cls": role_to_cls,
                       "cls_to_deep": cls_to_deep})
    return worlds


def build_passage(w, rng, comp_surface=False, comp_entities=None):
    """Build the world's passage.

    comp_surface=True (E49b, 2026-11-22): additionally write the composition
    SURFACE FORM `X is a M, so X is therefore C'.` into the passage -- but only
    for entities in comp_entities (the TRAINED ones).

    Why this is required before any composition conclusion: skill §3.3 says a
    corpus that never contains the composition surface leaves P2 measuring
    sentence novelty instead of composition. e32's four sentence shapes are
    `X is a C.` / `X is a M.` / `M is a C'.` / `C' is a D.` -- the P2 prefix
    shape appears in NONE of them, so the v1 reading (p2 = 0.193) is confounded.

    Held-out entities deliberately do NOT get the sentence: their P2 reading is
    then "can the pattern be applied to an entity never shown the pattern?"
    """
    lines = []
    comp_entities = set() if comp_entities is None else set(comp_entities)
    for e in w["ents"]:
        f = w["facts"][e]
        lines.append("%s is a %s." % (e, f["C"]))
        lines.append("%s is a %s." % (e, f["M"]))
        if comp_surface and e in comp_entities:
            c_one = w["role_to_cls"][f["M"]]
            lines.append("%s is a %s, so %s is therefore %s."
                         % (e, f["M"], e, c_one))
    for r, c in w["role_to_cls"].items():
        lines.append("%s is a %s." % (r, c))
    for c, d in w["cls_to_deep"].items():
        lines.append("%s is a %s." % (c, d))
    rng.shuffle(lines)
    return " ".join(lines), lines


def rotate_classes(w, rng):
    """2026-11-21 (E48): coherent taxonomic renaming.

    One derangement is applied to the class strings EVERYWHERE in the world
    (entity facts, role->class, class->deep), so the passage stays internally
    consistent and the onehop/twohop chains still derive. What changes is which
    STRING is now the correct answer: an individual that memorised the old name
    is now wrong, and must re-eat to fix it.

    This is the eps_env channel of theorem C: the environment makes a stored
    answer false. e30b's eps never did this -- it only priced movement.
    """
    old = list(w["cls"])
    for _ in range(50):
        new = old[:]
        rng.shuffle(new)
        if all(a != b for a, b in zip(old, new)):
            break
    else:
        return None
    m = dict(zip(old, new))
    for e in w["ents"]:
        w["facts"][e]["C"] = m[w["facts"][e]["C"]]
    w["role_to_cls"] = {r: m[c] for r, c in w["role_to_cls"].items()}
    w["cls_to_deep"] = {m[c]: d for c, d in w["cls_to_deep"].items()}
    w["cls"] = new
    return m


def probes_for(w, ei, with_p2=False):
    e = w["ents"][ei]
    f = w["facts"][e]
    c_one = w["role_to_cls"][f["M"]]
    c_two = w["cls_to_deep"][c_one]
    q = "%s is a" % e
    out = [("direct", q, f["C"], w["cls"]),
           ("onehop", q, c_one, w["cls"]),
           ("twohop", q, c_two, w["deep"])]
    if with_p2:
        # skill §3.3：把 GOLD 中间量直接交给它，问规则能不能打响。
        #
        # 2026-11-22 BUG FIX：v1 交的是 f["C"]（direct 的**答案**），
        # 而 onehop 链的中间量是 f["M"]（角色）。
        # 链条是  X --M--> role --role_to_cls--> c_one，中间量是 M 不是 C。
        # 交 C 会问一个推不出来的问题 -> v1 读数 0.138（低于 chance 0.20）。
        # 那个数字是仪器故障，不是“组合失败”。
        out.append(("p2", "%s is a %s, so %s is therefore" % (e, f["M"], e),
                    c_one, w["cls"]))
    return out


def make_rows(tok, passage, items, rng, k=K_CAND, no_context=False):
    """Rows = (kind, probe_index, prefix_ids, answer_ids, gold_slot). Chunkable.

    2026-11-21 (E48b): no_context=True 时探针前缀**不包含 passage**。
    理由：e32 原设计的 prefix = passage + 问题，所以答案永远在上下文里，
    世界改名后模型只需重读一次——实测漂移组 delta +0.0965 不低于无漂移 +0.0811。
    要测“记住的答案变错”，问题必须不带上下文，答案只能从参数里出。
    """
    rows, meta = [], []
    for pi, (kind, q, gold, pool) in enumerate(items):
        others = [c for c in pool if c != gold]
        rng.shuffle(others)
        cands = [gold] + others[:k - 1]
        rng.shuffle(cands)
        for slot, c in enumerate(cands):
            prefix = (q + " ") if no_context else (passage + "\n\n" + q + " ")
            pids = tok(prefix, truncation=True, max_length=MAXLEN - 12)["input_ids"]
            tids = tok(c, add_special_tokens=False)["input_ids"]
            rows.append((len(pids), pids, tids))
            meta.append((kind, pi, slot, slot == cands.index(gold)))
    return rows, meta


@torch.no_grad()
def score_rows(model, dev, rows, meta, pad):
    """Score all rows in chunks; return per (kind, probe) accuracy and ranks.

    Memory note: the full [n_rows, seq, vocab] logits tensor is what blew up at
    64 rows (6.9 GiB), so logits are kept only at the answer positions.
    """
    per = {}
    n_batch = (len(rows) + EVAL_BATCH - 1) // EVAL_BATCH
    for bi, start in enumerate(range(0, len(rows), EVAL_BATCH)):
        if n_batch > 12 and (bi % 12 == 0 or bi == n_batch - 1):
            # without this a 360M eval can sit silent for an hour and look hung
            print("      score %d/%d batches" % (bi + 1, n_batch), flush=True)
        chunk = rows[start:start + EVAL_BATCH]
        L = max(len(p) + len(t) for _, p, t in chunk)
        ids = torch.full((len(chunk), L), pad, dtype=torch.long, device=dev)
        att = torch.zeros((len(chunk), L), dtype=torch.long, device=dev)
        spans = []
        for r, (_, p, t) in enumerate(chunk):
            k = len(p) + len(t)
            ids[r, :k] = torch.tensor(p + t, device=dev)
            att[r, :k] = 1
            spans.append((len(p), len(t)))
        logits = model(input_ids=ids, attention_mask=att).logits
        for r, (st, ln) in enumerate(spans):
            # predict tids[0..ln-1] from positions st-1 .. st+ln-2
            pos = torch.arange(st - 1, st - 1 + ln, device=dev)
            tgt = ids[r, st:st + ln]
            sel = logits[r].index_select(0, pos).float()
            lp = torch.log_softmax(sel, dim=-1)
            s = lp[torch.arange(ln, device=dev), tgt].mean()
            kind, pi, slot, is_gold = meta[start + r]
            per.setdefault((kind, pi), []).append((slot, float(s), is_gold))
        del logits
        # 2026-11-21 perf fix: empty_cache() was called after EVERY batch.
        # It is a synchronous cudaFree and dominated the eval (432 batches at
        # n=456 -> ~5 s/batch on a 4060 Ti, i.e. an eval pass looked hung).
        # Only release every 24 batches; the peak tensor is per-batch anyway.
        if bi % 24 == 23:
            torch.cuda.empty_cache()
    out = {}
    for (kind, pi), lst in per.items():
        lst.sort()
        scores = [x[1] for x in lst]
        gslot = [x[0] for x in lst if x[2]][0]
        rank = sorted(range(len(scores)), key=lambda i: -scores[i]).index(gslot)
        out.setdefault(kind, []).append(rank)
    return out


def run(arm, model_name, steps, lr, layers, seed, probe_steps=0, rank=None,
        mix=False, drift_every=0, stop_at=0, drift_eval=False,
        kinds=("direct", "onehop", "twohop"), with_p2=False, no_context=False,
        comp_surface=False, eval_entities="train", n_demo=12):
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # 2026-11-29 (plan B): a 1.7B base in fp32 is 6.8 GiB of weights alone; with a
    # 537M fp32 adapter the run does not fit on an 8 GiB card and silently pages
    # over PCIe (measured: 100% util at 39 W, 84 s per eval batch). The base is
    # frozen, so its weights can live in bf16; the adapter stays fp32 in both
    # parameters and gradients, which is where the learning signal lives.
    _dt = {"bf16": torch.bfloat16, "bfloat16": torch.bfloat16,
           "fp16": torch.float16, "float16": torch.float16}.get(
               DTYPE, torch.float32)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=_dt).to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    mods = build_adapter(model, layers, rank)
    params = [p for m in mods for p in m.params()]
    for p in params:
        p.requires_grad_(True)
    n_adapt = sum(p.numel() for p in params)
    opt = torch.optim.SGD(params, lr=lr)
    pad = tok.pad_token_id

    worlds = build_worlds(tok)
    std = random.Random(SPLIT_SEED)
    for w in worlds:
        # 2026-11-22 (E49b): split FIRST, then build the passage, because the
        # composition surface is written only for TRAIN entities -- held-out
        # entities must never see the shape or the probe tests nothing.
        order = list(range(N_ENT_W))
        std.shuffle(order)
        w["held"] = order[:N_HELD]
        w["tr"] = order[N_HELD:]
        if comp_surface:
            # E49c: the composition sentence states the answer right beside the
            # entity name, so an entity that receives it must NOT be probed --
            # otherwise P2 measures copying, not composition. Demos teach the
            # pattern; probe entities test whether it transferred.
            w["demo"] = w["tr"][:n_demo]
            w["probe"] = w["tr"][n_demo:]
            _comp_e = [w["ents"][i] for i in w["demo"]]
        else:
            w["demo"] = []
            w["probe"] = w["tr"]
            _comp_e = None
        passage, lines = build_passage(w, random.Random(SPLIT_SEED + w["wi"]),
                                       comp_surface=comp_surface,
                                       comp_entities=_comp_e)
        ntok = len(tok(passage)["input_ids"])
        if ntok > MAXLEN - 12:
            raise SystemExit("REFUSE: world %d passage is %d tokens, window is %d. "
                             "Facts would be silently truncated."
                             % (w["wi"], ntok, MAXLEN - 12))
        w["passage"] = passage
        w["ntok"] = ntok
        if comp_surface:
            n_comp = sum(1 for ln in lines if " is therefore " in ln)
            if n_comp != len(w["demo"]):
                raise SystemExit("REFUSE: world %d has %d composition lines "
                                 "but %d demo entities."
                                 % (w["wi"], n_comp, len(w["demo"])))
            if not w["probe"]:
                raise SystemExit("REFUSE: world %d has no probe entities left "
                                 "after reserving demos." % w["wi"])

    total_ntok = sum(w["ntok"] for w in worlds)
    n_probe_per_kind = sum(len(w["tr"]) for w in worlds)
    print("arm=%s model=%s seed=%d worlds=%d probes/kind=%d K=%d chance=%.2f "
          "mix=%s passage_tokens=%s"
          % (arm, os.path.basename(model_name), seed, N_WORLD, n_probe_per_kind,
             K_CAND, 1.0 / K_CAND, mix, [w["ntok"] for w in worlds]), flush=True)

    train_pairs = []

    def build_train_pairs():
        """(w, entity, gold, kind) — rebuilt after every drift, because gold moved."""
        nonlocal train_pairs
        train_pairs = []
        for w in worlds:
            for ei in w["tr"]:
                e = w["ents"][ei]
                f = w["facts"][e]
                if arm.startswith("permuted"):
                    r = random.Random(SPLIT_SEED + 555 + w["wi"] * 1000 + ei)
                    wrong = [c for c in w["cls"] if c != f["C"]]
                    gold_direct = wrong[r.randrange(len(wrong))]
                    wrong2 = [c for c in w["cls"] if c != w["role_to_cls"][f["M"]]]
                    gold_one = wrong2[r.randrange(len(wrong2))]
                else:
                    gold_direct = f["C"]
                    gold_one = w["role_to_cls"][f["M"]]
                train_pairs.append((w, e, gold_direct, "direct"))
                if mix:
                    train_pairs.append((w, e, gold_one, "onehop"))

    build_train_pairs()

    n_trained_kinds = {}
    for tp in train_pairs:
        n_trained_kinds[tp[3]] = n_trained_kinds.get(tp[3], 0) + 1
    print("trained kinds: %s" % n_trained_kinds, flush=True)

    def eval_all(tag, entities="train"):
        agg = {}
        rng = random.Random(SPLIT_SEED + 7)
        for w in worlds:
            items = []
            pool = (w["probe"] if entities == "train" else w["held"])
            for ei in pool:
                items.extend([p for p in probes_for(w, ei, with_p2=with_p2)
                              if p[0] in kinds])
            rows, meta = make_rows(tok, w["passage"], items, rng,
                                   no_context=no_context)
            got = score_rows(model, dev, rows, meta, pad)
            for kind, ranks in got.items():
                agg.setdefault(kind, []).extend(ranks)
        out = {}
        for kind in kinds:
            ranks = agg.get(kind, [])
            if not ranks:
                continue
            acc = sum(1 for r in ranks if r == 0) / len(ranks)
            out[kind] = (acc, len(ranks), sum(ranks) / len(ranks))
            print("  %s %-7s acc=%.3f n=%d meanrank=%.2f"
                  % (tag, kind, acc, len(ranks), out[kind][2]), flush=True)
        return out

    pre = eval_all("PRE ")
    pre_held = eval_all("PRE-H", entities="held") \
        if eval_entities in ("held", "both") else None

    if probe_steps:
        steps = min(steps, probe_steps)

    def _ck_base():
        return os.path.join(OUT_J("ckpt"), "ck_%s_%s_L%d_lr%g_s%d_st%d%s%s%s%s.pt"
                            % (arm, os.path.basename(model_name).replace(".", ""),
                               layers, lr, seed, steps,
                               ("_cs_d%d" % n_demo) if comp_surface else "",
                               ("_nc" if no_context else ""),
                               ("_mix" if mix else ""),
                               ("" if DTYPE == "fp32" else "_" + DTYPE)))

    def save_ckpt(step, final=False):
        """Write the adapter atomically. A kill mid-write must never leave a
        half file where a resume would trust it."""
        path = _ck_base() + ("" if final else "_part")
        tmp = path + ".tmp"
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save({"mods": [m.state_dict() for m in mods],
                        "opt": opt.state_dict(),
                        "step": step,
                        "rng2": rng2.getstate(),
                        "meta": {"arm": arm, "model": model_name,
                                 "layers": layers, "lr": lr, "seed": seed,
                                 "steps": steps, "comp_surface": comp_surface,
                                 "n_demo": n_demo, "no_context": no_context,
                                 "mix": mix}}, tmp)
            os.replace(tmp, path)
            print("ckpt%s: %s (step %d)"
                  % ("" if final else " part", path, step), flush=True)
            return path
        except Exception as _e:
            print("ckpt FAILED (not fatal): %r" % (_e,), flush=True)
            return None

    t0 = time.time()
    model.train()
    rng2 = random.Random(seed)
    drift_curve = []
    drift_rng = random.Random(SPLIT_SEED + 4242)

    resume = os.environ.get("E32_RESUME", "").strip()
    start_step = 0
    if resume:
        if not os.path.exists(resume):
            raise SystemExit("REFUSE: E32_RESUME=%r does not exist. Starting a "
                             "fresh run here would silently produce a result "
                             "that looks resumed." % resume)
        elif drift_every:
            raise SystemExit("REFUSE: resume is exact only for static worlds; "
                             "drift_every=%d mutates the world between steps."
                             % drift_every)
        else:
            _st = torch.load(resume, map_location=dev, weights_only=False)
            for _m, _sd in zip(mods, _st["mods"]):
                _m.load_state_dict(_sd)
            if _st.get("opt"):
                opt.load_state_dict(_st["opt"])
            start_step = int(_st["step"])
            rng2.setstate(_st["rng2"])
            print("RESUME %s at step %d/%d"
                  % (os.path.basename(resume), start_step, steps), flush=True)

    for step in range(start_step + 1, steps + 1):
        if drift_every and step % drift_every == 0:
            for w in worlds:
                rotate_classes(w, drift_rng)
                w["passage"], _lines = build_passage(
                    w, random.Random(SPLIT_SEED + w["wi"] + 100000 * step))
            build_train_pairs()
            # 每次漂移都全量评测要 5 分钟，默认只记步数。--drift-eval 才测。
            if drift_eval:
                ev = eval_all("DRIFT%d" % step)
                drift_curve.append({"step": step,
                                   "direct": ev.get("direct", (None,))[0],
                                   "onehop": ev.get("onehop", (None,))[0]})
                model.train()
            else:
                drift_curve.append({"step": step})
        if stop_at and step > stop_at:
            break
        w, e, gold, _kind = train_pairs[rng2.randrange(len(train_pairs))]
        prefix = w["passage"] + "\n\n" + e + " is a "
        pids = tok(prefix, truncation=True, max_length=MAXLEN - 12)["input_ids"]
        tids = tok(gold, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        ids = torch.tensor(pids + tids, device=dev).unsqueeze(0)
        labels = torch.tensor([-100] * len(pids) + tids, device=dev).unsqueeze(0)
        opt.zero_grad(set_to_none=True)
        model(input_ids=ids, labels=labels).loss.backward()
        opt.step()
        if step % 1000 == 0 or step == steps:
            print("  step %4d (%.0fs)" % (step, time.time() - t0), flush=True)
            model.train()
        if CKPT_EVERY and step % CKPT_EVERY == 0 and step < steps:
            save_ckpt(step)

    # 2026-11-23: checkpoint AFTER training, BEFORE the (slow) eval, so a crash
    # in eval never costs the training run again. 2026-11-29: the same save now
    # also exists as a periodic partial, so a crash IN training does not either.
    save_ckpt(steps, final=True)

    post = eval_all("POST")
    post_held = eval_all("POSTH", entities="held") \
        if eval_entities in ("held", "both") else None

    res = {"arm": arm, "model": os.path.basename(model_name), "steps": steps,
           "lr": lr, "layers": layers, "seed": seed, "K": K_CAND,
           "mix_trained_kinds": n_trained_kinds,
           "rank": ("full" if rank is None else rank), "n_adapter_params": n_adapt,
           "chance": 1.0 / K_CAND, "split_seed": SPLIT_SEED,
           "n_world": N_WORLD, "n_ent_per_world": N_ENT_W,
           "n_train_entities": sum(len(w["tr"]) for w in worlds),
           "n_probe_per_kind": n_probe_per_kind,
           "passage_tokens": [w["ntok"] for w in worlds],
           "scaler": "rank", "pool": "synthetic", "tf32": True,
           "base_dtype": DTYPE,
           "wall_s": round(time.time() - t0, 1), "drift_every": drift_every,
           "stop_at": stop_at, "drift_curve": drift_curve,
           "kinds": list(kinds), "with_p2": with_p2, "no_context": no_context,
           "comp_surface": comp_surface, "eval_entities": eval_entities,
           "n_demo": n_demo,
           "n_probe_entities": sum(len(w["probe"]) for w in worlds)}
    print("\n" + "=" * 84)
    print("%-8s %10s %10s %9s %10s %9s" % ("probe", "pre", "post", "delta", "floor", "n"))
    # 2026-11-22：原来这里写死了三个种类，导致 --p2 的读数只打了屏没落盘。
    # 改成遍历实际跑过的种类。
    for kind in [k for k in ("direct", "onehop", "twohop", "p2") if k in pre]:
        if kind not in pre or kind not in post:
            continue
        a1, n1, _ = pre[kind]
        a2, n2, _ = post[kind]
        floor = 1.0 / math.sqrt(max(1, n1))
        print("%-8s %10.3f %10.3f %+9.3f %10.3f %9d" % (kind, a1, a2, a2 - a1, floor, n1))
        res.update({"pre_" + kind: round(a1, 4), "post_" + kind: round(a2, 4),
                    "delta_" + kind: round(a2 - a1, 4),
                    "floor_" + kind: round(floor, 4), "n_" + kind: n1})
    # 2026-11-22 (E49b)：held-out 实体的读数单独落盘，不能与 train 并排。
    if pre_held and post_held:
        print("-" * 84)
        print("HELD-OUT entities (never shown the composition surface)")
        for kind in [k for k in ("direct", "onehop", "twohop", "p2")
                     if k in pre_held]:
            if kind not in post_held:
                continue
            a1, n1, _ = pre_held[kind]
            a2, n2, _ = post_held[kind]
            floor = 1.0 / math.sqrt(max(1, n1))
            print("%-8s %10.3f %10.3f %+9.3f %10.3f %9d"
                  % (kind + "*", a1, a2, a2 - a1, floor, n1))
            res.update({"preH_" + kind: round(a1, 4),
                        "postH_" + kind: round(a2, 4),
                        "deltaH_" + kind: round(a2 - a1, 4),
                        "floorH_" + kind: round(floor, 4),
                        "nH_" + kind: n1})
    print("=" * 84)

    os.makedirs(OUT, exist_ok=True)
    _tag = ("e48" if (drift_every or stop_at) else "e32")
    f = os.path.join(OUT, "%s_%s%s_%s_L%d_r%s_lr%g_s%d_st%d_k%d%s%s.json"
                     % (_tag, arm, "_mix" if mix else "",
                        os.path.basename(model_name).replace(".", ""), layers,
                        ("full" if rank is None else rank), lr, seed, steps, K_CAND,
                        ("_de%d" % drift_every) if drift_every else "",
                        ("_sa%d" % stop_at) if stop_at else ""))
    if no_context:
        f = f.replace(".json", "_nc.json")
    if comp_surface:
        f = f.replace(".json", "_cs_d%d.json" % n_demo)
    if eval_entities != "train":
        f = f.replace(".json", "_ev%s.json" % eval_entities)
    # 2026-11-21: --p2 也必须在文件名里，否则会直接覆盖历史的 st3000_k5.json
    # （那里面是 +0.0958 的主结果）。文件名契约：所有会变的降雨都要进去。
    if with_p2:
        f = f.replace(".json", "_p2.json")
    # 2026-11-29: base dtype changes the numerics, so it belongs in the name.
    if DTYPE != "fp32":
        f = f.replace(".json", "_%s.json" % DTYPE)
    json.dump(res, open(f, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("written:", f, flush=True)
    return res


def summarize():
    # only full runs; the --probe-steps smoke files would widen the spread and
    # are not measurements of anything
    files = sorted(f for f in glob.glob(os.path.join(OUT, "e32_*_st*.json"))
                   if "_st100_" not in f and "_st200_" not in f)
    if not files:
        print("no e32 results")
        return
    rows = [json.load(open(f, encoding="utf-8")) for f in files]
    kinds = ["direct", "onehop", "twohop"]

    def mk(r):
        """(training mechanism, n). Both matter:

        A trained mix is a DIFFERENT mechanism from direct-only, and an n=152 run
        has a different floor (0.0811) from an n=456 run (0.0468). Pooling them
        produced a 360M row with n=6 and floor 0.0811 whose content was a
        weighted average of two differently-ruled measurements. Blocked here.
        """
        return (("mix" if (r.get("mix_trained_kinds") or {}).get("onehop") else "direct"),
                r.get("n_direct") or r.get("n_probe_per_kind") or 0)

    print("\n" + "#" * 92)
    print("%-10s %-14s %-6s %-6s %3s " % ("arm", "model", "rank", "train", "n") +
          "".join("%11s" % k for k in kinds))
    for arm in sorted({r["arm"] for r in rows}):
        for mdl in sorted({r["model"] for r in rows}):
            for rk in sorted({str(r.get("rank", "full")) for r in rows}):
                for tr in sorted({mk(r) for r in rows}):
                    sub = [r for r in rows if r["arm"] == arm and r["model"] == mdl
                           and str(r.get("rank", "full")) == rk and mk(r) == tr]
                    if not sub:
                        continue
                    print("%-10s %-14s %-6s %-6s n=%-4s %3d "
                          % (arm, mdl, rk, tr[0], tr[1], len(sub)) +
                          "".join("%11.3f" % (sum(r["delta_" + k] for r in sub) / len(sub))
                                  for k in kinds))
    print("#" * 92)
    print("\ncontent(A) = delta_real - delta_permuted;  per-probe floor = 1/sqrt(n)")
    print("%-16s %-6s %-6s %-6s %-7s %11s %11s %10s %s"
          % ("model", "rank", "train", "n", "probe", "content", "spread", "floor", "verdict"))
    for mdl in sorted({r["model"] for r in rows}):
        for rk in sorted({str(r.get("rank", "full")) for r in rows}):
            for tr in sorted({mk(r) for r in rows}):
                real = [r for r in rows if r["arm"] == "real" and r["model"] == mdl
                        and str(r.get("rank", "full")) == rk and mk(r) == tr]
                perm = [r for r in rows if r["arm"].startswith("permuted")
                        and r["model"] == mdl
                        and str(r.get("rank", "full")) == rk and mk(r) == tr]
                if not real or not perm:
                    continue
                for k in kinds:
                    rv = [r["delta_" + k] for r in real]
                    pv = [r["delta_" + k] for r in perm]
                    ct = sum(rv) / len(rv) - sum(pv) / len(pv)
                    spread = (max(max(rv) - min(rv), max(pv) - min(pv))
                              if max(len(rv), len(pv)) > 1 else None)
                    # L11 DOUBLE RULER: the per-probe floor is 1/sqrt(n), NOT the
                    # seed spread. A reading that clears the spread but sits far
                    # below 1/sqrt(n) is noise, and calling it TRANSFER is exactly
                    # the mistake that produced the r16 false positive.
                    ns = [r.get("n_" + k) for r in real if r.get("n_" + k)]
                    floor = (1.0 / math.sqrt(ns[0])) if ns else None
                    if spread is None:
                        v = "UNVERIFIED"
                    elif ct <= 0:
                        v = "NO_TRANSFER"
                    elif floor is None:
                        v = "NO_FLOOR_IN_FILE"
                    elif ct < floor:
                        v = "BELOW_FLOOR"
                    elif ct > spread:
                        v = "TRANSFER"
                    else:
                        v = "INSIDE_SPREAD"
                    print("%-16s %-6s %-6s n=%-4s %-7s %+11.4f %-11s %10s %s"
                          % (mdl, rk, tr[0], tr[1], k, ct,
                             ("%.4f" % spread) if spread is not None else "n/a",
                             ("%.4f" % floor) if floor else "n/a", v))
    print("#" * 92)
    print("READ ORDER: direct first. If content(direct) is not TRANSFER, onehop/")
    print("twohop are UNINTERPRETABLE -- not 'no generalisation'.")
    print("L11: a verdict also needs content >= 1/sqrt(n). BELOW_FLOOR is not")
    print("      a small effect; it is no measurable effect at this sample size.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="real", choices=["real", "permuted"])
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rank", type=int, default=None,
                    help="low-rank adapter rank; omit for the full-rank adapter")
    ap.add_argument("--mix", action="store_true",
                    help="also train the one-hop target (e32d): does teaching the "
                         "first hop unlock the second?")
    ap.add_argument("--probe-steps", type=int, default=0)
    ap.add_argument("--drift-every", type=int, default=0,
                    help="E48: every N steps, rename the world's classes everywhere "
                         "(coherent taxonomic rename). A stored answer becomes false; "
                         "re-eating is the only way to fix it. 0 = off (e32 behaviour).")
    ap.add_argument("--stop-at", type=int, default=0,
                    help="E48: stop training after this many steps but keep evaluating "
                         "(the 'learned early, then quit' arm). 0 = never stop.")
    ap.add_argument("--drift-eval", action="store_true",
                    help="E48: also evaluate at every drift event (~5 min each).")
    ap.add_argument("--kinds", default="direct,onehop,twohop",
                    help="E48: which probe kinds to evaluate. Each kind costs a full "
                         "pass; the drift question only needs `direct`.")
    ap.add_argument("--p2", action="store_true",
                    help="E49: add the P2 probe (gold intermediate handed over). "
                         "Tests whether the rule fires, as distinct from multi-hop.")
    ap.add_argument("--no-context", action="store_true",
                    help="E48b: probe WITHOUT the passage in the prefix. Required to "
                         "test staleness: with the passage in context the answer is "
                         "still there after a drift, so nothing can go stale.")
    ap.add_argument("--comp-surface", action="store_true",
                    help="E49b: write `X is a M, so X is therefore C'.` into the "
                         "passage for TRAIN entities only. Without this the P2 probe "
                         "measures sentence novelty (skill §3.3).")
    ap.add_argument("--n-demo", type=int, default=12,
                    help="E49c: how many train entities per world receive the "
                         "composition surface. Those are NOT probed; P2 is read "
                         "on the remaining probe entities.")
    ap.add_argument("--eval-entities", default="train",
                    choices=["train", "held", "both"],
                    help="E49b: also score the held-out entities, which never see "
                         "the composition surface.")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.summarize:
        summarize()
        return 0
    if a.sweep:
        for arm in ("real", "permuted"):
            for seed in (0, 1, 2):
                print("\n" + "=" * 84)
                run(arm, a.model, a.steps, a.lr, a.layers, seed, rank=a.rank,
                    mix=a.mix)
        summarize()
        return 0
    _kinds = tuple(k.strip() for k in a.kinds.split(",") if k.strip())
    run(a.arm, a.model, a.steps, a.lr, a.layers, a.seed, a.probe_steps, a.rank,
        mix=a.mix, drift_every=a.drift_every, stop_at=a.stop_at,
        drift_eval=a.drift_eval, kinds=_kinds, with_p2=a.p2,
        no_context=a.no_context, comp_surface=a.comp_surface,
        eval_entities=a.eval_entities, n_demo=a.n_demo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
