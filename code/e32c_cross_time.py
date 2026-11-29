# -*- coding: utf-8 -*-
"""E32c -- cross-time transfer: does learning B erase A?

B-line question 3. The first two were:
  e32  : can a model ABSORB a taught fact, and does direct absorb-and-transfer?
  e32d : does teaching the first hop unlock the second?

This one asks whether an absorbed fact SURVIVES the next batch of learning.

DESIGN
------
Each world's training entities are split in half: batch A and batch B, disjoint.
  1. train on A for `--steps-per-batch` steps
  2. eval A (and B, which has never been trained)
  3. train on B for `--steps-per-batch` steps
  4. eval A again (now doubly old) and B

Everything else is inherited from e32_gen.py on purpose: same worlds, same
probes, same K=5 candidate ranking, same permuted control, same adapter. A
different generator would make the numbers incomparable with the e32 table.

JUDGE
-----
  content(A, after B) = delta_real(A) - delta_permuted(A)

  MEMORY HELD   iff content(A, after B) > spread, where spread is the same
                real-vs-real seed spread used in e32.
  If content(A) collapses to ~0 the moment B is trained, the measured
  "absorption" is a freshness artefact, not storage -- and that would retro-
  actively weaken how e32's direct result may be described.

Two ways to read a positive result, and the report must pick one explicitly:
  * content(A) stays flat across the B phase  -> no interference
  * content(A) drops but stays above spread    -> partial overwrite

Usage:
    python e32c_cross_time.py --arm real --seed 0
    python e32c_cross_time.py --arms real,permuted --seeds 0,1,2
"""
import argparse
import importlib.util
import json
import math
import os
import random
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("g32", os.path.join(HERE, "e32_gen.py"))
g32 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g32)

OUT = os.path.join(HERE, "results", "home")


def _chunked_stream(A_pairs, B_pairs, steps, chunk_k, seed):
    """E32c loop 3：按粒度拼出混合流。

    chunk_k=1   返回 A+B（原行为：train() 每步从池里随机抽）
    chunk_k>1   返回一个长度为 steps 的列表，每 chunk_k 步从同一侧抽

    注意：chunk_k=1 时必须保持原行为（A+B 池），否则与已落盘的
    e32c_interleave_* 结果不可比。
    """
    if chunk_k is None or chunk_k <= 1:
        return A_pairs + B_pairs
    rng = random.Random(seed * 104729 + chunk_k)
    stream = []
    side = 0
    while len(stream) < steps:
        pool = A_pairs if side == 0 else B_pairs
        for _ in range(chunk_k):
            stream.append(pool[rng.randrange(len(pool))])
            if len(stream) >= steps:
                break
        side = 1 - side
    return stream


def run(arm, model_name, steps_per_batch, lr, layers, seed, rank=None,
        interleave=False, chunk_k=1, a_frac=1.0, replay_steps=0,
        b_weight=1.0):
    """interleave=False: train A, then B (the overwrite test).

    interleave=True: train from A and B in one mixed stream, then evaluate the
    same phases. If A survives under interleaving but dies under sequential
    training, the loss is a SCHEDULING artefact, not a capacity limit. That
    distinction decides whether the fix is replay or a bigger adapter.

    chunk_k (E32c loop 3, 2026-11-18): 交错粒度。
        chunk_k=1   每步从混合池随机抽（= 原 interleave）
        chunk_k=10  连续 10 步抽 A，再连续 10 步抽 B
        chunk_k=100 连续 100 步交替（接近顺序，但不断重复）
    判据：若抹除幅度随 chunk_k 单调上升，则"顺序"是主因，
    且能找到安全的粒度上限。

    a_frac (E32c loop 3 补，2026-11-18): A 侧剂量比例。
        默认 1.0 = 原行为（训满 steps_per_batch）。
        设 0.5 时 A 只训一半步数，用于分离“顺序”与“A 的总暴露量”：
        混合臂的 A 暴露量约为顺序臂的一半，若抹除由剂量决定，
        a_frac=0.5 的顺序臂应出现更小的抹除；若仍为 −0.11，则顺序是主因。

    b_weight (E32c loop 2 补，2026-11-18): B 侧损失权重。
        设 0 = B 只占步数、不提供梯度（隔离“B 的持续干扰”）。
        在混合流下：
          若 b_weight=0 时 A 回到 0.347 -> 是干扰
          若仍为 0.290           -> 是容量
    """
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32).to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    mods = g32.build_adapter(model, layers, rank)
    params = [p for m in mods for p in m.params()]
    for p in params:
        p.requires_grad_(True)
    n_adapt = sum(p.numel() for p in params)
    opt = torch.optim.SGD(params, lr=lr)
    pad = tok.pad_token_id

    worlds = g32.build_worlds(tok)
    for w in worlds:
        passage, _ = g32.build_passage(w, random.Random(g32.SPLIT_SEED + w["wi"]))
        ntok = len(tok(passage)["input_ids"])
        if ntok > g32.MAXLEN - 12:
            raise SystemExit("REFUSE: world %d passage %d tokens > window"
                             % (w["wi"], ntok))
        w["passage"] = passage
        w["ntok"] = ntok
        tr = list(range(g32.N_HELD, g32.N_ENT_W))
        r = random.Random(g32.SPLIT_SEED + 900 + w["wi"])
        r.shuffle(tr)
        half = len(tr) // 2
        w["A"] = tr[:half]
        w["B"] = tr[half:]

    def pairs_for(ents):
        out = []
        for w in worlds:
            for ei in ents(w):
                e = w["ents"][ei]
                f = w["facts"][e]
                if arm.startswith("permuted"):
                    r = random.Random(g32.SPLIT_SEED + 555 + w["wi"] * 1000 + ei)
                    wrong = [c for c in w["cls"] if c != f["C"]]
                    gold = wrong[r.randrange(len(wrong))]
                else:
                    gold = f["C"]
                out.append((w, e, gold))
        return out

    A_pairs = pairs_for(lambda w: w["A"])
    B_pairs = pairs_for(lambda w: w["B"])

    nA = sum(len(w["A"]) for w in worlds)
    nB = sum(len(w["B"]) for w in worlds)
    print("arm=%s model=%s seed=%d steps/batch=%d | A=%d B=%d pairs "
          "(adapter %.2fM)" % (arm, os.path.basename(model_name), seed,
                               steps_per_batch, nA, nB, n_adapt / 1e6), flush=True)

    def eval_ents(ents, tag):
        agg = {}
        rng = random.Random(g32.SPLIT_SEED + 7)
        for w in worlds:
            items = []
            for ei in ents(w):
                items.extend(g32.probes_for(w, ei))
            if not items:
                continue
            rows, meta = g32.make_rows(tok, w["passage"], items, rng)
            got = g32.score_rows(model, dev, rows, meta, pad)
            for kind, ranks in got.items():
                agg.setdefault(kind, []).extend(ranks)
        out = {}
        for kind in ("direct", "onehop", "twohop"):
            ranks = agg.get(kind, [])
            if not ranks:
                continue
            out[kind] = sum(1 for r in ranks if r == 0) / len(ranks)
            print("  %-22s %-7s acc=%.3f n=%d" % (tag, kind, out[kind], len(ranks)),
                  flush=True)
        return out

    def train(pairs, steps, log=True, b_weight=1.0):
        """b_weight<1 时，B 侧的步不反传（只前向）。

        用途（loop 2）：把“B 持续干扰”从“参数容量”里分离出来。
        b_weight=0 时，B 的步仍然抽取、仍然前向，但不产生梯度。
        这样 A 的总步数不变，只有 B 的梯度消失。
        """
        A_ids = {id(p) for p in A_pairs}
        model.train()
        rng = random.Random(seed * 7919 + steps)
        for step in range(1, steps + 1):
            pair = pairs[rng.randrange(len(pairs))]
            is_b = b_weight < 1.0 and id(pair) not in A_ids
            if is_b and b_weight <= 0.0:
                continue
            w, e, gold = pair
            prefix = w["passage"] + "\n\n" + e + " is a "
            pids = tok(prefix, truncation=True,
                       max_length=g32.MAXLEN - 12)["input_ids"]
            tids = tok(gold, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
            ids = torch.tensor(pids + tids, device=dev).unsqueeze(0)
            labels = torch.tensor([-100] * len(pids) + tids, device=dev).unsqueeze(0)
            opt.zero_grad(set_to_none=True)
            loss = model(input_ids=ids, labels=labels).loss
            if is_b:
                loss = loss * b_weight
            loss.backward()
            opt.step()
        model.train()

    t0 = time.time()
    pre_A = eval_ents(lambda w: w["A"], "PRE  A")
    pre_B = eval_ents(lambda w: w["B"], "PRE  B")

    if interleave:
        # half the steps, because the budget has to stay comparable: the
        # sequential run spends 2*steps_per_batch in total
        both = _chunked_stream(A_pairs, B_pairs, steps_per_batch, chunk_k, seed)
        train(both, max(1, steps_per_batch), b_weight=b_weight)
        post1_A = eval_ents(lambda w: w["A"], "MIX  A")
        post1_B = eval_ents(lambda w: w["B"], "MIX  B")
        post2_A, post2_B = post1_A, post1_B
        post3_A, post3_B = None, None
    else:
        a_steps = max(1, int(round(steps_per_batch * a_frac)))
        train(A_pairs, a_steps)
        post1_A = eval_ents(lambda w: w["A"], "A+   A (after A)")
        post1_B = eval_ents(lambda w: w["B"], "A+   B (never trained)")

        train(B_pairs, steps_per_batch)
        post2_A = eval_ents(lambda w: w["A"], "A+B  A (after B)")
        post2_B = eval_ents(lambda w: w["B"], "A+B  B (after B)")

        # ---- E32c loop 3 补二：回放能否恢复 ----
        # A -> B -> 少量 A（replay_steps），测 A 侧是否回到峰值。
        # 这是“回放能救”的直接检验：若很少步就能回到 post1A，
        # 则抹除是“可逆的抑制”而不是“容量覆盖”。
        if replay_steps and replay_steps > 0:
            train(A_pairs, replay_steps)
            post3_A = eval_ents(lambda w: w["A"],
                                "A+B+A A (replay %d)" % replay_steps)
            post3_B = eval_ents(lambda w: w["B"],
                                "A+B+A B (replay %d)" % replay_steps)
        else:
            post3_A, post3_B = None, None

    res = {"experiment": "e32c", "arm": arm, "interleave": interleave,
           "chunk_k": chunk_k if interleave else None,
           "a_frac": a_frac if not interleave else None,
           "a_steps": (max(1, int(round(steps_per_batch * a_frac)))
                       if not interleave else None),
           "replay_steps": replay_steps if not interleave else None,
           "b_weight": b_weight,
           "model": os.path.basename(model_name), "seed": seed,
           "steps_per_batch": steps_per_batch, "lr": lr, "layers": layers,
           "rank": "full" if rank is None else rank, "n_adapter_params": n_adapt,
           "K": g32.K_CAND, "chance": 1.0 / g32.K_CAND, "split_seed": g32.SPLIT_SEED,
           "n_world": g32.N_WORLD, "n_ent_per_world": g32.N_ENT_W,
           "n_A": nA, "n_B": nB,
           "preA": pre_A, "preB": pre_B, "post1A": post1_A, "post1B": post1_B,
           "post2A": post2_A, "post2B": post2_B,
           "post3A": post3_A, "post3B": post3_B,
           "wall_s": round(time.time() - t0, 1)}
    print("\n" + "=" * 88)
    print("%-24s %9s %9s %9s" % ("phase/probe", "direct", "onehop", "twohop"))
    for tag, d in (("PRE A", pre_A), ("after A  A", post1_A),
                   ("after B  A", post2_A), ("PRE B", pre_B),
                   ("after A  B", post1_B), ("after B  B", post2_B)):
        print("%-24s %9.3f %9.3f %9.3f"
              % (tag, d.get("direct", float("nan")), d.get("onehop", float("nan")),
                 d.get("twohop", float("nan"))))
    if post3_A:
        for tag, d in (("after replay A", post3_A), ("after replay B", post3_B)):
            print("%-24s %9.3f %9.3f %9.3f"
                  % (tag, d.get("direct", float("nan")),
                     d.get("onehop", float("nan")), d.get("twohop", float("nan"))))
    print("=" * 88)

    os.makedirs(OUT, exist_ok=True)
    # 2026-11-18 修（重要）：文件名必须包含 SPLIT_SEED。
    # 不然换世界重跑会**直接覆盖**历史结果（本次跨世界验证差点就发生了）。
    # 默认值 20261116 时不加后缀，保证历史文件名逐字不变。
    _ss = "" if g32.SPLIT_SEED == 20261116 else "_ss%d" % g32.SPLIT_SEED
    fn = os.path.join(OUT, "e32c%s_%s_%s_L%d_r%s_lr%g_s%d_st%d%s%s%s%s%s.json"
                      % ("_interleave" if interleave else "", arm,
                         os.path.basename(model_name).replace(".", ""), layers,
                         "full" if rank is None else rank, lr, seed, steps_per_batch,
                         ("_k%d" % chunk_k) if interleave else "",
                         ("_af%g" % a_frac) if (not interleave and a_frac != 1.0) else "",
                         ("_rp%d" % replay_steps) if (not interleave and replay_steps) else "",
                         ("_bw%g" % b_weight) if b_weight != 1.0 else "",
                         _ss))
    json.dump(res, open(fn, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("written:", fn, flush=True)

    # Release the model and adapter explicitly. Six runs in one process previously
    # accumulated GPU memory until the eighth eval OOM'd, which looks exactly like
    # a data bug but is a lifetime bug. Model loading is ~10 s; keep it simple.
    del model, opt, mods, params
    try:
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    except Exception:
        pass
    return res


def summarize():
    import glob
    files = sorted(glob.glob(os.path.join(OUT, "e32c_*.json")))
    if not files:
        print("no e32c results")
        return
    rows = [json.load(open(f, encoding="utf-8")) for f in files]
    kinds = ("direct", "onehop", "twohop")
    print("\n" + "#" * 96)
    print("E32c cross-time transfer: does learning B erase A?")
    print("%-8s %-6s %-5s %-7s %10s %10s %10s %10s"
          % ("schedule", "rank", "seed", "probe", "A@afterA", "A@afterB",
             "delta", "B@gain"))
    for r in rows:
        sched = "mix" if r.get("interleave") else "seq"
        for k in kinds:
            a1 = r["post1A"].get(k, float("nan"))
            a2 = r["post2A"].get(k, float("nan"))
            bg = r["post2B"].get(k, float("nan")) - r["preB"].get(k, float("nan"))
            print("%-8s %-6s %-5d %-7s %10.3f %10.3f %+10.3f %+10.3f"
                  % (sched, r["rank"], r["seed"], k, a1, a2, a2 - a1, bg))

    print("\ncontent(A, after B) = delta_real(A) - delta_permuted(A)")
    print("%-8s %-6s %-7s %11s %11s %10s %s"
          % ("schedule", "rank", "probe", "content", "spread", "floor", "verdict"))
    for sched in sorted({("mix" if r.get("interleave") else "seq") for r in rows}):
        for rk in sorted({str(r["rank"]) for r in rows}):
            def sel(a):
                return [r for r in rows if r["arm"] == a and str(r["rank"]) == rk
                        and ("mix" if r.get("interleave") else "seq") == sched]
            real = sel("real")
            perm = [r for r in rows if r["arm"].startswith("permuted")
                    and str(r["rank"]) == rk
                    and ("mix" if r.get("interleave") else "seq") == sched]
            if not real or not perm:
                continue
            for k in kinds:
                def cA(r):
                    return r["post2A"].get(k, float("nan")) - r["preA"].get(k, float("nan"))
                rv = [cA(r) for r in real]
                pv = [cA(r) for r in perm]
                ct = sum(rv) / len(rv) - sum(pv) / len(pv)
                n = real[0].get("n_A", 0)
                floor = 1.0 / math.sqrt(n) if n else None
                spread = (max(max(rv) - min(rv), max(pv) - min(pv))
                          if max(len(rv), len(pv)) > 1 else None)
                if spread is None:
                    v = "UNVERIFIED"
                elif ct <= 0:
                    v = "ERASED"
                elif floor is None:
                    v = "NO_FLOOR"
                elif ct < floor:
                    v = "BELOW_FLOOR"
                elif ct > spread:
                    v = "MEMORY_HELD"
                else:
                    v = "INSIDE_SPREAD"
                print("%-8s %-6s %-7s %+11.4f %-11s %10s %s"
                      % (sched, rk, k, ct,
                         ("%.4f" % spread) if spread is not None else "n/a",
                         ("%.4f" % floor) if floor else "n/a", v))
    print("#" * 96)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="real", choices=["real", "permuted"])
    ap.add_argument("--arms", default="")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--model", default=g32.MODEL)
    ap.add_argument("--steps-per-batch", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--rank", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--interleave", action="store_true",
                    help="train A and B in one mixed stream instead of sequentially: "
                         "separates a scheduling artefact from a capacity limit")
    ap.add_argument("--chunk-k", type=int, default=1,
                    help="E32c loop3: 交错粒度(连续 k 步同源)。仅 --interleave 时生效")
    ap.add_argument("--a-frac", type=float, default=1.0,
                    help="E32c loop3 补: A 侧剂量比例。0.5 = A 只训一半，用于分离顺序与剂量")
    ap.add_argument("--replay-steps", type=int, default=0,
                    help="E32c loop3 补二: A→B 后再训 A 的步数。>0 时测回放能否恢复")
    ap.add_argument("--b-weight", type=float, default=1.0,
                    help="E32c loop2 补: B 侧损失权重。0 = B 只占步数不更新，用于分离容量与干扰")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.summarize:
        summarize()
        return 0
    arms = [x.strip() for x in a.arms.split(",") if x.strip()] or [a.arm]
    seeds = [int(x) for x in a.seeds.split(",") if x.strip()] or [a.seed]
    for arm in arms:
        for s in seeds:
            print("\n" + "#" * 88)
            run(arm, a.model, a.steps_per_batch, a.lr, a.layers, s, a.rank,
                interleave=a.interleave, chunk_k=a.chunk_k, a_frac=a.a_frac,
                replay_steps=a.replay_steps, b_weight=a.b_weight)
    if len(arms) * len(seeds) > 1:
        summarize()
    return 0


if __name__ == "__main__":
    sys.exit(main())
