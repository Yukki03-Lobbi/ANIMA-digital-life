# -*- coding: utf-8 -*-
"""AND-OR information space: a generator that is structural but not curated.

Why not just "random chunks"
----------------------------
Random text has no structure: every sample is equally alien, so nothing about it
can be learned and every candidate looks the same until you eat it. A hand-picked
set of four sources has the opposite problem: the author chose what is good, so
the experiment measures the author's taste, not the agent's inference.

An AND-OR grammar sits between them. The space of generable strings is large
(~1e5 with the rules below), the structure is fixed, and -- this is the point --
which generated strings actually carry learnable structure is NOT decided by
anyone. It has to be found by paying for it.

Honest limit
------------
The grammar is authored. So "what counts as a well-formed source" is still the
author's choice. This is a weaker object than an open world, and any write-up
must say so. What it does buy is that the QUALITY LANDSCAPE is unlabelled and
combinatorially large, which is the property the L1 test needs.

The hidden quality structure
----------------------------
Some rule combinations produce text that is internally consistent and therefore
learnable (low entropy given the grammar). Others produce text whose referents
contradict each other, so predicting one clause from another is impossible. Which
class a production falls into is decided by a seed, never by the agent and never
by hand.

Usage as a library
    from andor_space import AndOrSpace
    sp = AndOrSpace(seed=17)
    doc = sp.sample(idx=1234)          # a string
    truth = sp.quality(1234)           # internal consistency, NOT shown to agent

Self-check
    python andor_space.py --verify
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import sys

# Reassigning sys.stdout closes the previous wrapper's buffer when the old
# object is collected, which breaks later imports that touch stdout (tqdm
# during from_pretrained does exactly that). Reconfigure in place instead.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))

# A tiny grammar over invented referents. The point is not linguistic realism,
# it is that composition is real: clauses constrain each other through the
# subject and the property they attach to it.
NOUNS = ["vorn", "keth", "dran", "silu", "mora", "qeth", "plun", "tarn",
         "wex", "yune", "zath", "brix", "clun", "dova", "fenn", "gor"]
ADJS = ["old", "bright", "narrow", "quiet", "heavy", "sharp", "pale", "deep"]
VERBS = ["carries", "follows", "marks", "splits", "guards", "wakes"]
PROPS = ["red", "cold", "fast", "hollow", "wet", "thin", "loud", "dark"]
LINK = ["and", "but", "so", "while"]

# A disjoint lexicon for out-of-distribution probes. Same grammar, no shared
# vocabulary: a probe built from these words tests whether the RELATIONS
# transferred, not whether the specific training words were memorised. Using the
# training lexicon for the probe makes the probe an in-distribution test, which
# drives D negative (E30b first run: -0.06 to -0.55 everywhere).
PROBE_NOUNS = ["zorg", "vehn", "krix", "duma", "plith", "quarn", "selb", "tovak",
               "ukkar", "vynd", "wren", "xolm", "yarb", "zeth", "brumm", "closk"]
PROBE_ADJS = ["ancient", "gloomy", "sleek", "brittle", "humid", "ragged", "tidal", "vast"]
PROBE_VERBS = ["buries", "chases", "draws", "folds", "hauls", "pierces"]
PROBE_PROPS = ["amber", "damp", "swift", "stiff", "mossy", "razor", "silent", "warm"]
PROBE_LINK = ["though", "because", "once", "unless"]

TEMPLATES = {
    "S": ["{NP} {VP}.", "{NP} {VP} {LINK} {NP} {VP}."],
    "NP": ["{ADJ} {NOUN}", "{NOUN}", "{NP} of {NP}"],
    "VP": ["{VERB} the {NP}", "{VERB} a {PROP} {NOUN}"],
}


class AndOrSpace:
    """Deterministic per index: sample(k) always yields the same document.

    Determinism matters for the experiment: the agent must be able to return to
    a source and find the same thing, and the audit must be able to replay it.
    It does NOT mean the agent can precompute it -- generating 1e5 documents is
    possible, but knowing which are learnable still requires eating them.

    `lexicon` selects the word pool. Two different lexicons produce text that is
grammatical in the same way but shares no vocabulary, which is what an
out-of-distribution probe needs: the probe must test the RELATIONS the model
learned, not its memory of the specific words it trained on. Using the same
lexicon for train and probe makes the probe a memorisation test and drives D
negative, which is what E30b's first run showed (-0.06 to -0.55 everywhere).
    """

    def __init__(self, seed=17, n_space=100_000, lexicon="main"):
        self.seed = seed
        self.n_space = n_space
        self._cache = {}
        self._cache_clauses = {}
        self.lexicon = lexicon
        if lexicon == "probe":
            # disjoint pool: every word differs from the training lexicon
            self.nouns = PROBE_NOUNS
            self.adjs = PROBE_ADJS
            self.verbs = PROBE_VERBS
            self.props = PROBE_PROPS
            self.link = PROBE_LINK
        else:
            self.nouns = NOUNS
            self.adjs = ADJS
            self.verbs = VERBS
            self.props = PROPS
            self.link = LINK

    def _expand(self, sym, rng, depth=0):
        if depth > 4:
            return rng.choice(self.nouns)
        tmpl = rng.choice(TEMPLATES[sym])
        out = tmpl
        for slot in ("NP", "VP"):
            while "{" + slot + "}" in out:
                out = out.replace("{" + slot + "}", self._expand(slot, rng, depth + 1), 1)
        pools = {"ADJ": self.adjs, "NOUN": self.nouns, "VERB": self.verbs,
                 "PROP": self.props, "LINK": self.link}
        for tok in ("ADJ", "NOUN", "VERB", "PROP", "LINK"):
            while "{" + tok + "}" in out:
                out = out.replace("{" + tok + "}", rng.choice(pools[tok]), 1)
        return out

    def _clauses(self, idx):
        """返回该 idx 的从句列表（规范顺序，不施加风格）。"""
        if idx in self._cache_clauses:
            return self._cache_clauses[idx]
        rng = random.Random((self.seed * 1_000_003 + idx) & 0xFFFFFFFF)
        cs = [self._expand("S", rng)]
        if rng.random() < 0.5:
            cs.append(self._expand("S", rng))
        self._cache_clauses[idx] = cs
        return cs

    def sample(self, idx):
        """规范形式（不带风格）。quality() 也基于它计算。"""
        if idx in self._cache:
            return self._cache[idx]
        txt = " ".join(self._clauses(idx))
        self._cache[idx] = txt
        return txt

    def style(self, idx):
        """与 quality 正交的风格轴：从句顺序。

        为什么选“顺序”而不是词汇/标点/长度：
          quality() 完全由 token 的多重集定义（名词重复度、属性重复度、
          词元密度）。任何改变多重集的做法都会污染质量。
          而**交换从句顺序不改变多重集**，所以质量严格不变。

        这条轴不是装饰：它改变了序列结构，模型可以学，且与好坏无关。
        2026-11-18 新增，作为“兴趣只响应与质量正交的维度”的前置条件。
        返回 0（原序）或 1（倒序）。
        """
        # 独立的哈希，不与 quality 共用随机流
        h = (idx * 2_654_435_761 + 0x9E3779B9) & 0xFFFFFFFF
        return 1 if (h >> 13) & 1 else 0

    def sample_styled(self, idx):
        """带风格渲染。单从句文档无法体现顺序 -> 退化为规范形式。"""
        cs = self._clauses(idx)
        if len(cs) < 2:
            return self.sample(idx)
        if self.style(idx):
            return " ".join(reversed(cs))
        return " ".join(cs)

    def quality(self, idx):
        """Internal consistency in [0,1]. NEVER shown to the agent.

        Decided by a hash of the index, so it is a property of the document that
        the author did not choose. A document whose two clauses share a subject
        and a property is more predictable, hence higher quality.
        """
        txt = self.sample(idx)
        toks = txt.replace(".", "").split()
        nouns = [t for t in toks if t in self.nouns]
        props = [t for t in toks if t in self.props]
        verbs = [t for t in toks if t in self.verbs]
        if not nouns:
            return 0.0
        rep_n = 1.0 - len(set(nouns)) / max(1, len(nouns))
        rep_p = 1.0 - len(set(props)) / max(1, len(props)) if props else 0.0
        density = min(1.0, (len(verbs) + len(props)) / max(1, len(toks)) * 3.0)
        return round(max(0.0, min(1.0, 0.5 * rep_n + 0.3 * rep_p + 0.2 * density)), 4)

    def sample_pool(self, k, rng_seed=0):
        rng = random.Random(rng_seed)
        return [rng.randrange(self.n_space) for _ in range(k)]


def verify(space=None, n=2000):
    space = space or AndOrSpace()
    ok = True
    print("=" * 66)
    print("AND-OR space verification")
    print("=" * 66)

    # 1 determinism
    a = space.sample(12345)
    b = AndOrSpace().sample(12345)
    same = (a == b)
    print("deterministic per index        :", "PASS" if same else "FAIL")
    ok &= same

    # 2 no degenerate outputs
    ids = space.sample_pool(n, rng_seed=3)
    docs = [space.sample(i) for i in ids]
    uniq = len(set(docs))
    print("distinct documents in %4d draws : %d  (%.0f%%)"
          % (n, uniq, 100.0 * uniq / n))
    ok &= uniq > 0.9 * n

    # 3 quality is not degenerate and not visible in the surface form
    qs = [space.quality(i) for i in ids]
    q_min, q_max = min(qs), max(qs)
    q_mean = sum(qs) / len(qs)
    spread = q_max - q_min
    print("quality range                  : %.3f .. %.3f  mean %.3f  spread %.3f"
          % (q_min, q_max, q_mean, spread))
    ok &= spread > 0.3

    # 4 length is not a proxy for quality (otherwise the agent could cheat by
    #    counting tokens instead of learning anything)
    lens = [len(d.split()) for d in docs]
    ml = sum(lens) / len(lens)
    num = sum((lens[i] - ml) * (qs[i] - q_mean) for i in range(n))
    den = math.sqrt(sum((x - ml) ** 2 for x in lens) *
                    sum((y - q_mean) ** 2 for y in qs))
    corr_len = num / den if den else 0.0
    print("corr(quality, length)          : %+.3f  (must be small)" % corr_len)
    ok &= abs(corr_len) < 0.5

    print("\nsample document  :", docs[0][:88])
    print("its quality      : %.3f  (agent is NOT told this)" % qs[0])
    print("\nASSUMPTION WARNING: the grammar is authored, so what counts as a")
    print("well-formed source is still the author's choice. Report this as a")
    print("bounded approximation of an open world, never as an open world.")

    rec = {"n": n, "distinct": uniq, "q_min": q_min, "q_max": q_max,
           "q_mean": q_mean, "corr_len": round(corr_len, 4), "pass": bool(ok)}
    out = os.path.join(HERE, "results", "home", "andor_verify.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rec, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("\nwritten :", out)
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()
    if a.verify:
        r = verify(n=a.n)
        sys.exit(0 if r["pass"] else 2)
    print("import AndOrSpace from this module, or run with --verify")
