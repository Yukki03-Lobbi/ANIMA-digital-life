# -*- coding: utf-8 -*-
"""E30b : the living-organism harness, but the world is now GENERATED.

Why the world had to change
---------------------------
E30 used six sources sampled at fixed offsets from one C4 file. Two problems
followed, both structural rather than tunable:

  1  The candidate set was chosen by me. Whatever the organism "selected" was
     selecting among six things an author put there, so the experiment measured
     my taste in sources, not its ability to find anything.
  2  Every source was the same kind of text, so dJ differed across sources only
     by noise, and selection had nothing to select.

and_or_space.py fixes exactly that: a grammar whose space of productions is large
(~1e5), deterministic per index, and whose QUALITY is decided by a hash of the
index -- not by me. The agent can generate every document, but which ones carry
learnable structure still has to be found by eating them.

What is inherited unchanged
    the bath (RDSEED -> Langevin), the four arms, the four drift environments,
    the paired D estimator, L5/L8/L9. None of that depends on the world.

What changes
    world   : S sources, each a fixed bundle of AND-OR documents
    quality : documents vary in internal consistency, so some sources are
              genuinely more compressible than others -- this is the thing
              selection is supposed to find
    probe   : the paired window is built from GENERATED text too, and every
              source keeps its own probe span, so D never mixes sources

Honest limit
    The grammar is authored, so "well-formed" is still my choice. This is a
    bounded approximation of an open world and must be reported as such. What it
    does buy is an unlabelled quality landscape of large size, which is the
    property the selection test needs.

    python e30b_gen.py --smoke
    python e30b_gen.py --arm both --env slow --steps 120
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from thermal_bath import ThermalBath, HardwareEntropy
from andor_space import AndOrSpace

OUT = os.path.join(HERE, "results", "home")
MODEL = "HuggingFaceTB/SmolLM2-135M"

S = 6                 # sources
DOCS_PER_SRC = 6      # documents per source bundle
CHUNK_LEN = 128
PROBE_PANELS = 8      # independent probe windows per source
BATCH = 8
EPS_DT = 1.0
KAPPA0 = 0.079

ENVS = {"static": 0.0, "slow": 0.05, "fast": 0.15, "abrupt": 0.05}
ABRUPT_AT, ABRUPT_TO = 60, 0.5
D_STAR = math.log(2.0)


class DeltaW(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        w = base.weight
        self.dW = torch.nn.Parameter(torch.zeros(w.shape, dtype=torch.float32,
                                                  device=w.device))

    def forward(self, x):
        return self.base(x) + torch.nn.functional.linear(x.float(), self.dW).to(x.dtype)


def build_adapter(model, layers=4):
    mods = []
    n = model.model.layers
    for i in range(len(n) - layers, len(n)):
        L = n[i]
        for name in ("q_proj", "v_proj", "o_proj"):
            setattr(L.self_attn, name, DeltaW(getattr(L.self_attn, name)))
            mods.append(getattr(L.self_attn, name))
        for name in ("up_proj", "down_proj"):
            setattr(L.mlp, name, DeltaW(getattr(L.mlp, name)))
            mods.append(getattr(L.mlp, name))
    return mods


def build_world(tok, dev, seed=17):
    """S source bundles drawn from the AND-OR space.

    NO quality label is attached. An earlier version of this file ranked sources by
    `AndOrSpace.quality` (a function of repeated nouns and verb density), but
    e30b_quality_probe.py measured corr(quality, loss) = -0.113 over 600 documents:
    the statistic does not predict how well the model fits the text, so ranking by
    it would have ranked noise.

    What replaces it: nothing. The organism must discover which sources pay by
    eating at them, and dJ is the only way it can know. That is the whole point of
    the framework -- a source's value is not readable in advance, it has to be
    paid for. Injecting a precomputed ranking here would hand the organism the
    answer it is supposed to acquire.

    Source bundles draw disjoint index ranges so one source's material never
    appears in another's probe.
    """
    space = AndOrSpace(seed=seed)
    per = 2000                      # index stride per source, so ranges are disjoint
    bundles = []
    for k in range(S):
        idxs = [k * per + j for j in range(DOCS_PER_SRC)]
        bundles.append(idxs)
    return space, bundles


def build_probe_space(seed=17):
    """A SEPARATE space for probes: same grammar, disjoint lexicon.

    This is the fix for the defect found in E30b's first run, where D came out
    between -0.06 and -0.55 for every arm. Those readings were negative because
    the probe was drawn from the same lexicon as training: eating the training
    text made the probe easier, so D measured learning, not damage.

    A probe that shares no vocabulary with training moves only when the model has
    learned something that generalises beyond the words it saw -- relations, not
    strings. Drift damage and forgetfulness then show up as a genuine rise.
    """
    return AndOrSpace(seed=seed + 991, lexicon="probe")


def source_texts(space, k):
    """Documents for source k, with a REAL learnability difference between sources.

    If every source is an equally wide slice of the grammar, they are all equally
    hard and selection is again choosing among identical things. So source k is
    built from a restricted slice: source 0 repeats a single template family while
    source S-1 spans the whole grammar.

    The restriction is not labelled anywhere. It shows up only as a difference in
    how much a gradient step buys, which is dJ -- so the organism can discover it
    by eating, and cannot read it in advance. That is the only form of source
    quality this framework is allowed to use.
    """
    level = k / max(1, S - 1)             # 0 = narrow, 1 = full grammar
    per = 2000
    idxs = [k * per + j for j in range(DOCS_PER_SRC)]
    txt = []
    for j, i in enumerate(idxs):
        if level < 0.5:
            # narrow sources: one repeated structure, so the model can fit it
            txt.append(space.sample(k * per + (j % 2)))
        else:
            txt.append(space.sample(i))
    return txt


def chunkify(tok, texts, n, dev):
    """Tokenise texts and cut into exactly n fixed-length chunks."""
    ids = []
    for t in texts:
        ids += tok(t)["input_ids"]
        ids += [tok.eos_token_id]
    while len(ids) < n * CHUNK_LEN:
        ids = ids + ids
    ids = ids[: n * CHUNK_LEN]
    return torch.tensor(ids, device=dev).view(n, CHUNK_LEN)


class PRNGBath:
    """E36 对照臂：同样的 OU 递推，但 xi 来自固定种子的伪随机数。

    用途：把"硬件热噪声"这一个因素单独摘出来。若 greedy+prng 与 greedy+hw
    的 D_end 在 seed spread 内无差别，则硬件熵源对系统行为没有可测贡献。
    """

    def __init__(self, sigma, theta, seed=0):
        import random as _r
        self.sigma, self.theta = float(sigma), float(theta)
        self._rng = _r.Random(seed)
        self.w = 0.0
        self.n = 0
        self.t_last = time.perf_counter()

    def step(self, dt=None):
        now = time.perf_counter()
        dt = max(1e-6, now - self.t_last) if dt is None else dt
        self.t_last = time.perf_counter()
        a = math.exp(-self.theta * dt)
        b = math.sqrt((self.sigma ** 2 / (2.0 * self.theta)) * (1.0 - a * a))
        self.w = a * self.w + b * self._rng.gauss(0.0, 1.0)
        self.n += 1
        return self.w


def run(arm, env, steps, lr, sigma_param, bath_sigma, bath_theta, seed,
        model_name=None, bath_source="hw",
        interest_beta=0.05, interest_c=0.05, rest_n=20, rest_pen=0.3,
        interest_tau=2000.0, critical_tau=400.0, imprint_eta=1.0,
        theta_source="hw", interest_sigma=0.005, imprint_gain=0.5,
        taste_beta=0.2, taste_amp=0.5, taste_tau=120.0, taste_k=8.0,
        bored_n=0, bored_pen=0.0, bored_flat=0.0, dgate_tax_frac=0.5):
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name or MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name or MODEL, dtype=torch.float32).to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mods = build_adapter(model, layers=4)
    params = [m.dW for m in mods]
    for p in params:
        p.requires_grad_(True)

    space, bundles = build_world(tok, dev, seed=seed + 17)
    probe_space = build_probe_space(seed=seed + 17)

    # per source: TRAIN region and a DISJOINT PROBE region, both generated
    train_txt = {k: source_texts(space, k) for k in range(S)}
    probe_idx = {k: [(k + 1) * 5000 + j for j in range(PROBE_PANELS)] for k in range(S)}
    probe_txt = {k: [probe_space.sample(i) for i in probe_idx[k]] for k in range(S)}

    train_chunks = {k: chunkify(tok, train_txt[k], 8, dev) for k in range(S)}
    probe_chunks = {k: chunkify(tok, probe_txt[k], PROBE_PANELS, dev) for k in range(S)}

    def mean_loss(chunks):
        with torch.no_grad():
            return float(model(chunks, labels=chunks).loss.item())

    base = {k: mean_loss(probe_chunks[k]) for k in range(S)}

    def D_of(k):
        """Paired reading on GENERATED text: same probe, birth vs current model."""
        now = mean_loss(probe_chunks[k])
        return math.log(max(1e-9, now / base[k]))

    has_bath = arm in ("noise", "both", "greedy") and bath_source != "none"
    if not has_bath:
        bath = None
    elif bath_source == "prng":
        bath = PRNGBath(sigma=bath_sigma, theta=bath_theta, seed=seed)
    else:
        bath = ThermalBath(sigma=bath_sigma, theta=bath_theta, hw=HardwareEntropy())

    rng = random.Random(seed)
    visits = {k: 0 for k in range(S)}
    dJ_seen = {k: [] for k in range(S)}
    # E30b-dgate：每源摄入后的长期结构变化（D 的前后差）
    dD_seen = {k: [] for k in range(S)}
    streak = {k: 0 for k in range(S)}
    trace, bath_log = [], []
    t = 0.0
    here = 0
    wire_fail = 0
    eats_n = 0
    ticks_n = 0.0
    gate_bind = 0
    gate_tested = 0

    def eps_at(step):
        if env == "abrupt" and step >= ABRUPT_AT:
            return ABRUPT_TO
        return ENVS[env]

    print("    no source labels: dJ is the only information about which source pays",
          flush=True)

    # ---- E37: interest field (only built for the interest arm) ----
    # 与旧热浴的区别：theta 是**每源一个**的慢变量，出生时由硬件熵定初值；
    # 旧热浴是全局标量，加在 score 上等于加常数，argmax 不变（E36b 已证）。
    field = None
    if arm == "interest":
        from e37_interest import InterestField
        field = InterestField(S, seed=seed, tau=interest_tau,
                              critical_tau=critical_tau,
                              imprint_eta=imprint_eta, source=theta_source,
                              sigma=interest_sigma, imprint_gain=imprint_gain)

    # ---- E44: taste 臂（时距 × 出生偏好 × 置信门控） ----
    # theta_s(t) = theta0_s · A · exp(−age/tau) / (1 + n_s/k)
    # theta0 直接作为信号系数（L26），置信门控使饱和源不再受兴趣影响。
    taste = None
    if arm == "taste":
        from andor_space import AndOrSpace as _AS
        _sp = _AS(seed=seed + 17)
        # 每个源一个风格位：用该源探针区首个文档的 style，与 quality 正交
        styles = [_sp.style(probe_idx[k][0]) for k in range(S)]
        if theta_source == "hw":
            hw_t = HardwareEntropy()
            _d = [hw_t.normal() for _ in range(2)]
        else:
            _r = random.Random(seed)
            _d = [_r.gauss(0, 1) for _ in range(2)]
        _m = max(abs(x) for x in _d) or 1.0
        taste = {
            "styles": styles,
            "theta0": [x / _m for x in _d],
            "last": [0.0, 0.0],
            "count": [0, 0],
            "amp": taste_amp, "tau": taste_tau, "k": taste_k,
        }

    for step in range(1, steps + 1):
        eps_now = eps_at(step)
        w = bath.step() if has_bath else 0.0
        if has_bath:
            bath_log.append(w)

        if arm == "T0" or arm == "starve":
            target = 0
        elif arm == "dgate":
            # E30b-dgate（2026-11-18）：门控判据换成**长期 ΔD**。
            # L 线的病灶是“单步 ΔJ ≠ 长期 D”；本臂直接用 dD_seen 做判据。
            fresh = [k for k in range(S) if visits[k] == 0 and k != here]
            if fresh:
                target = fresh[0]
            else:
                mdd = {k: sum(v) / len(v) for k, v in dD_seen.items() if v}
                if not mdd:
                    target = here
                else:
                    best = min(mdd, key=mdd.get)
                    if best == here:
                        target = here
                    else:
                        hops = min(abs(here - best), S - abs(here - best))
                        ticks = hops * 4.0 * EPS_DT
                        # E30b-dgate v2（2026-11-18）量纲修正：
                        # 原来 tax = ticks*eps*KAPPA0 ≈ 0.0158，
                        # 而 adv = ΔD 之差在 1e-3 量级 -> 绑定率 100%、只走 6 步。
                        # 修法：tax 按 ΔD 自身的尺度归一，
                        # 用跨源 ΔD 的极差作为尺子（scale_dd）。
                        vals_dd = list(mdd.values())
                        scale_dd = (max(vals_dd) - min(vals_dd)) if len(vals_dd) > 1 else 0.0
                        if scale_dd <= 0:
                            scale_dd = 1e-3
                        tax = dgate_tax_frac * scale_dd
                        adv = mdd.get(here, 0.0) - mdd[best]
                        gate_tested += 1
                        if adv > tax:
                            target = best
                        else:
                            gate_bind += 1
                            target = here
        elif arm == "taste":
            fresh = [k for k in range(S) if visits[k] == 0 and k != here]
            if fresh:
                target = fresh[0]
            else:
                mdj = {k: sum(v) / len(v) for k, v in dJ_seen.items() if v}
                if not mdj:
                    target = here
                else:
                    vals = list(mdj.values())
                    scale = (max(vals) - min(vals)) if len(vals) > 1 else 0.0
                    if scale <= 0:
                        scale = 1e-3
                    score = {}
                    for k in mdj:
                        s = taste["styles"][k]
                        age = t - taste["last"][s]
                        th = (taste["theta0"][s] * taste["amp"]
                              * math.exp(-age / taste["tau"])
                              / (1.0 + taste["count"][s] / taste["k"]))
                        ucb = interest_c / math.sqrt(1 + visits[k])
                        score[k] = mdj[k] + ucb + taste_beta * scale * th
                    target = max(score, key=score.get)
        elif arm == "noise":
            target = rng.randrange(S)
        elif arm == "interest":
            field.drift(1.0)
            fresh = [k for k in range(S) if visits[k] == 0 and k != here]
            if fresh:
                target = fresh[0]
            else:
                mdj = {k: sum(v) / len(v) for k, v in dJ_seen.items() if v}
                if not mdj:
                    target = here
                else:
                    vals = list(mdj.values())
                    scale = (max(vals) - min(vals)) if len(vals) > 1 else 0.0
                    if scale <= 0:
                        scale = 1e-3          # 退化为只靠兴趣，记录下来
                    score = {}
                    for k in mdj:
                        ucb = interest_c / math.sqrt(1 + visits[k])
                        rest = rest_pen * scale * max(0, streak[k] - rest_n)
                        score[k] = mdj[k] + ucb + \
                            interest_beta * scale * field.theta[k] - rest
                    best = max(score, key=score.get)
                    # interest 臂**直接走**，不套 ΔJ>tax 门控。
                    # 2026-11-18 修：第一版抄了 both 的门控 -> walks 343->23、
                    # D_end 0.0943->0.2548，几乎原封不动复制了 both 的崩溃。
                    # 原因：偏好选出新源后，移动到新源的第一步是纯支出，门控
                    # 把它拦下 -> 锁死原地 -> 偏好永远无法实现为行为。
                    # 兴趣场的整个目的就是探索，不能再套一个阻止探索的闸。
                    target = best
                    gate_tested += 1
                    if best != here:
                        hops_chk = min(abs(here - best), S - abs(here - best))
                        _tax = hops_chk * 4.0 * EPS_DT * eps_now * KAPPA0
                        _adv = mdj[best] - mdj.get(here, 0.0)
                        if not (_adv > 0 and _adv > _tax):
                            gate_bind += 1   # 仅记账：门控本会拦截多少次
        else:
            fresh = [k for k in range(S) if visits[k] == 0 and k != here]
            if fresh:
                target = fresh[0]
            else:
                mdj = {k: sum(v) / len(v) for k, v in dJ_seen.items() if v}
                if not mdj:
                    target = here
                else:
                    score = {k: mdj[k] + w * 10.0 for k in mdj}
                    best = max(score, key=score.get)
                    if best == here:
                        target = here
                    else:
                        hops = min(abs(here - best), S - abs(here - best))
                        ticks = hops * 4.0 * EPS_DT
                        tax = ticks * eps_now * KAPPA0
                        # ---- 待腻项（E30b-待腻，2026-11-18，v2）----
                        # L 线发现：门控在 life600 下只走 22 步却吃 198 次，
                        # 87% 摄取集中在同一个源（L_LINE_GATE_REVERSAL）。
                        # 原因：门控判据是单步 ΔJ，吃干的源仍有微小正收益，
                        # 而移到新源的第一步是纯支出 -> 门控系统性选择“待在原地”。
                        #
                        # v1（错）：把 tax 变大 -> `adv > tax` 更难成立 -> 更不动。
                        #   实测 walks 23->14，D_end 0.1736->0.3161（更差）。
                        #
                        # v2：待腻应当**降低移动的阈值**，而不是抬高它。
                        #   同一个源待久了，这次移动就变便宜（相当于“受不了了”）。
                        #   tax 除以 (1 + pen*stuck)，stuck 越大、离开越容易。
                        if bored_n > 0:
                            stuck = max(0, streak[here] - bored_n)
                            tax = tax / (1.0 + bored_pen * stuck)
                            tax = max(tax, -bored_flat * eps_now * KAPPA0 * stuck)
                        adv = mdj[best] - mdj.get(here, 0.0)
                        gate_tested += 1
                        if arm == "greedy" or (adv > 0 and adv > tax):
                            target = best
                        else:
                            gate_bind += 1
                            target = here

        if target != here:
            before = D_of(here)
            ticks = EPS_DT * min(abs(here - target), S - abs(here - target)) * 4.0
            t += ticks
            ticks_n += ticks
            here = target
            after = D_of(here)
            if eps_now > 0 and eats_n > 0 and abs(after - before) <= 1e-12:
                wire_fail += 1
            trace.append({"step": step, "ev": "walk", "to": here,
                          "ticks": ticks, "t": round(t, 3), "D": round(after, 5)})

        before = mean_loss(train_chunks[here][:BATCH])
        D_prev = D_of(here)
        if arm == "starve":
            # 2026-11-21 对照：**永不进食**。不回传、不扰动权重。
            # 预期 D 恒等于 0（不是“接近 0”，是逐位 0）：
            # 权重从未离开出生态，所以 D=log(base/base)。
            # 这是“不吃即不死”这个度量漏洞的直接测量。
            dJ = 0.0
        else:
            model.train()
            for bp in range(BATCH):
                c = train_chunks[here][bp % 8]
                for m in mods:
                    m.dW.grad = None
                model(input_ids=c.unsqueeze(0), labels=c.unsqueeze(0)).loss.backward()
                with torch.no_grad():
                    for p in params:
                        if p.grad is not None:
                            p.sub_(p.grad, alpha=lr)
            if has_bath and sigma_param > 0:
                with torch.no_grad():
                    for p in params:
                        p.add_(torch.randn_like(p) * (sigma_param * abs(w) + 1e-9))
            model.eval()

            dJ = before - mean_loss(train_chunks[here][:BATCH])
        t += EPS_DT
        D_new = D_of(here)
        if arm == "dgate":
            dD_seen[here].append(D_new - D_prev)
        eats_n += (0 if arm == "starve" else 1)
        visits[here] += (0 if arm == "starve" else 1)
        # 2026-11-18 修：原写法 `0 if k == here else v` 把**当前源清零**、
        # 其他源保留，语义完全反了，导致 max_streak 永远是 1，
        # “待腻”项永远不触发（e30b_both_slow_*_bored.json 实证）。
        # 正确：非当前源归零，当前源累加。
        streak = {k: (v if k == here else 0) for k, v in streak.items()}
        streak[here] += 1
        dJ_seen[here].append(dJ)
        if taste is not None:
            _s = taste["styles"][here]
            taste["last"][_s] = t
            taste["count"][_s] += 1
        if field is not None and not field.imprinted[here]:
            _prior = [x for kk, vs in dJ_seen.items() if kk != here for x in vs]
            _surprise = dJ - (sum(_prior) / len(_prior) if _prior else 0.0)
            field.imprint(here, _surprise)
        trace.append({"step": step, "ev": ("wait" if arm == "starve" else "eat"),
                      "src": here, "dJ": round(dJ, 5),
                      "D": round(D_new, 5), "t": round(t, 2)})

        if step % 30 == 0:
            print("    %-6s %-6s step %3d D=%.4f here=%d visits=%s"
                  % (arm, env, step, D_new, here, list(visits.values())), flush=True)

    D_end = D_of(here)
    # ---- efficiency: per-eat rates, independent of lifetime (fixed 2026-11-16) ----
    # old denom = ticks*eps*KAPPA0 + max(0, sum(D for trace[-2:]))
    # two defects:
    #   1) the second term is not a cost, only 'D of the last two steps' -- arbitrary;
    #   2) the first term is identically 0 when eps=0 (static), so the denom
    #      collapsed onto that arbitrary term and eta drifted with lifetime
    #      (600-step readings 123/181 were artifacts).
    # new: divide numerator and denominator by eats_n -> per-eat gain and per-eat tax.
    # static has tax=0 -> 'no tax to save', efficiency undefined, reported as None.
    gain = sum(max(0.0, x["dJ"]) for x in trace if x["ev"] == "eat")
    eat_div = max(1, eats_n)
    gain_per_eat = gain / eat_div
    tax_total = ticks_n * ENVS[env] * KAPPA0
    tax_per_eat = tax_total / eat_div
    eta_v2 = (gain / tax_total) if tax_total > 1e-6 else None
    D_per_eat = D_end / eat_div
    bl = bath_log
    rec = {"arm": arm, "env": env, "eps0": ENVS[env], "has_bath": has_bath,
           "sigma_param": sigma_param if has_bath else 0.0,
           "lifetime": eats_n, "ticks": round(ticks_n, 2),
           "walks": sum(1 for x in trace if x["ev"] == "walk"),
           "distinct": sum(1 for v in visits.values() if v > 0),
           "visits": visits, "still": sum(1 for x in trace if x["ev"] == "walk") == 0,
           "D_end": round(D_end, 5), "D_star": D_STAR,
           "D_per_eat": round(D_per_eat, 8),
           "gain_total": round(gain, 5), "gain_per_eat": round(gain_per_eat, 8),
           "tax_total": round(tax_total, 5), "tax_per_eat": round(tax_per_eat, 8),
           "eta_v2": (round(eta_v2, 4) if eta_v2 is not None else None),
           "eta_def": "gain/tax_total, tax=ticks*eps*KAPPA0; None when tax==0 (static)",
           "gate_bind": gate_bind, "gate_tested": gate_tested,
           "bored": {"n": bored_n, "pen": bored_pen, "flat": bored_flat},
           "max_streak": max(streak.values()) if streak else 0,
           "wire_fail": wire_fail,
           "bath_mean": round(sum(bl) / len(bl), 6) if bl else None,
           "bath_std": (round((sum((x - sum(bl) / len(bl)) ** 2 for x in bl) / len(bl)) ** 0.5, 6)
                        if bl else None),
           "seed": seed, "world": "andor", "git_commit":
           os.popen("git rev-parse --short HEAD").read().strip(),
           "interest": (field.snapshot() if field is not None else None),
           "taste": ({"styles": taste["styles"],
                      "theta0": [round(x, 5) for x in taste["theta0"]],
                      "last": [round(x, 1) for x in taste["last"]],
                      "count": taste["count"],
                      "amp": taste["amp"], "tau": taste["tau"],
                      "k": taste["k"]} if taste is not None else None),
           "interest_params": ({"beta": interest_beta, "c": interest_c,
                                "rest_n": rest_n, "rest_pen": rest_pen,
                                "tau": interest_tau, "critical_tau": critical_tau,
                                "imprint_eta": imprint_eta,
                                "imprint_gain": imprint_gain,
                                "interest_sigma": interest_sigma,
                                "theta_source": theta_source}
                               if field is not None else None),
           "bath_log": (bl if len(bl) <= 5000 else
                        [bl[i] for i in range(0, len(bl), max(1, len(bl) // 5000))]),
           "trace": trace[-200:]}
    return rec


t0_r = [time.time()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="both",
                    choices=["T0", "noise", "both", "greedy", "interest", "taste", "dgate", "starve"])
    ap.add_argument("--env", default="slow", choices=list(ENVS))
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--sigma-param", type=float, default=0.0)
    ap.add_argument("--bath-sigma", type=float, default=0.01)
    ap.add_argument("--bath-theta", type=float, default=100.0)
    ap.add_argument("--bath-source", default="hw",
                    choices=["hw", "prng", "none"])
    ap.add_argument("--interest-beta", type=float, default=0.05)
    ap.add_argument("--interest-c", type=float, default=0.05)
    ap.add_argument("--rest-n", type=int, default=20)
    ap.add_argument("--rest-pen", type=float, default=0.3)
    ap.add_argument("--interest-tau", type=float, default=2000.0)
    ap.add_argument("--critical-tau", type=float, default=400.0)
    ap.add_argument("--imprint-eta", type=float, default=1.0)
    ap.add_argument("--theta-source", default="hw", choices=["hw", "prng"])
    ap.add_argument("--interest-sigma", type=float, default=0.005)
    ap.add_argument("--imprint-gain", type=float, default=0.5)
    ap.add_argument("--taste-beta", type=float, default=0.2)
    ap.add_argument("--taste-amp", type=float, default=0.5)
    ap.add_argument("--taste-tau", type=float, default=120.0)
    ap.add_argument("--taste-k", type=float, default=8.0)
    ap.add_argument("--bored-n", type=int, default=0,
                    help="待腻：同一源连续吃多少次后抬高税负（0=关闭）")
    ap.add_argument("--bored-pen", type=float, default=0.0,
                    help="待腻：每多停一次，tax 乘 (1+pen*k)")
    ap.add_argument("--bored-flat", type=float, default=0.0,
                    help="待腻：每多停一次，tax 加 flat*eps*KAPPA0")
    ap.add_argument("--dgate-tax-frac", type=float, default=0.5,
                    help="dgate: tax 占跨源 ΔD 极差的比例（0=只要求最优，1=要求满幅度）")
    ap.add_argument("--model", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    kw = dict(model_name=a.model, bath_source=a.bath_source,
              interest_beta=a.interest_beta, interest_c=a.interest_c,
              rest_n=a.rest_n, rest_pen=a.rest_pen,
              interest_tau=a.interest_tau, critical_tau=a.critical_tau,
              imprint_eta=a.imprint_eta, theta_source=a.theta_source,
              interest_sigma=a.interest_sigma, imprint_gain=a.imprint_gain,
              taste_beta=a.taste_beta, taste_amp=a.taste_amp,
              taste_tau=a.taste_tau, taste_k=a.taste_k,
              bored_n=a.bored_n, bored_pen=a.bored_pen, bored_flat=a.bored_flat,
              dgate_tax_frac=a.dgate_tax_frac)

    if a.smoke:
        a.steps = 12
        a.arm, a.env = "both", "slow"
        t0_r[0] = time.time()
        r = run(a.arm, a.env, a.steps, a.lr, 1e-2, a.bath_sigma, a.bath_theta, 0, **kw)
        print("  -> life=%d ticks=%s walks=%d still=%s distinct=%d eta=%s wfail=%d"
              % (r["lifetime"], r["ticks"], r["walks"], r["still"], r["distinct"],
                 r["eta_v2"], r["wire_fail"]), flush=True)
        checks = [("L3 every arm ate", r["lifetime"] > 0),
                  ("L5 wiring moves D", r["wire_fail"] == 0),
                  ("P0 movement happened", r["walks"] > 0),
                  ("P1 not still", not r["still"])]
        bad = [n for n, v in checks if not v]
        for n, v in checks:
            print("    %-22s %s" % (n, "ok" if v else "FAIL"))
        if bad:
            print("  !! failed:", bad)
            sys.exit(2)
        print("    smoke checks passed.")
        return

    os.makedirs(OUT, exist_ok=True)
    jobs = ([(m, e) for e in ("static", "slow") for m in ("T0", "noise", "both", "greedy")]
            if a.sweep else [(a.arm, a.env)])
    rows = []
    for arm, env in jobs:
        t0_r[0] = time.time()
        r = run(arm, env, a.steps, a.lr, a.sigma_param, a.bath_sigma,
                a.bath_theta, a.seed, **kw)
        # 文件名必须包含所有会变化的超参 —— 含 life/步数（2026-11-16 修）
        # 事故：600 步那次直接覆盖了 120 步的结果文件，因为名字里没有步数。
        # 文件名必须包含所有会变的超参（2026-11-17 铁律）
        # interest 臂额外带 beta/c/rest，否则 sweep 会互相覆盖
        if arm == "interest":
            extra = "_b%g_c%g_rn%d_rp%g_ts%s" % (
                a.interest_beta, a.interest_c, a.rest_n, a.rest_pen,
                a.theta_source)
        elif arm == "taste":
            # 2026-11-18 修：taste 臂的参数原来没进文件名，
            # 导致 beta 扫描会互相覆盖（违反既有铁律）。
            extra = "_tb%g_ta%g_tt%g_tk%g_ts%s" % (
                a.taste_beta, a.taste_amp, a.taste_tau, a.taste_k,
                a.theta_source or "hw")
        else:
            extra = "_bs%s" % a.bath_source
        if a.model:
            extra += "_" + a.model.split("/")[-1]
        if a.tag:
            extra += "_" + a.tag
        fn = os.path.join(
            OUT, "e30b_%s_%s_sp%g_life%d_lr%g_seed%d%s.json"
            % (arm, env, r["sigma_param"], a.steps, a.lr, a.seed, extra))
        json.dump(r, open(fn, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        rows.append(r)
        print("  -> life=%d walks=%d still=%s distinct=%d eta=%s gate=%d/%d"
              % (r["lifetime"], r["walks"], r["still"], r["distinct"], r["eta_v2"],
                 r["gate_bind"], r["gate_tested"]), flush=True)

    print("\n%-7s %-7s %6s %6s %6s %8s %9s" %
          ("arm", "env", "life", "walks", "still", "eta", "D_end"))
    for r in rows:
        print("%-7s %-7s %6d %6d %6s %8s %9.4f"
              % (r["arm"], r["env"], r["lifetime"], r["walks"], r["still"],
                 r["eta_v2"], r["D_end"]))
    sf = os.path.join(OUT, "e30b_SUMMARY_gen_life%d_lr%g_seed%d.json"
                      % (a.steps, a.lr, a.seed))
    json.dump({"rows": [{k: v for k, v in r.items() if k != "trace"} for r in rows]},
              open(sf, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("\nSUMMARY written.", sf)
    return 0


if __name__ == "__main__":
    sys.exit(main())
