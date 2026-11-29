<div align="center">

# To Live Is to Decay

**A paradigm for digital life: definition, minimal architecture, benchmark, and the substrate hypothesis.**

Working paper · Phase 1 · November 2026

[![arXiv](https://img.shields.io/badge/arXiv-pending-lightgrey)](.) [![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-dataset-yellow)](https://huggingface.co/datasets/Aria27-Yukki/to-live-is-to-decay) [![Paper](https://img.shields.io/badge/paper-PDF-b31b1b)](paper/To-Live-Is-to-Decay.pdf)

</div>

> **Life is not a capability you can add. It is a shape of loss you cannot avoid.**

This repository holds the phase-1 architecture in shareable form: the principle, the minimal viable
organism that implements it, the benchmark that makes its readings attributable, the six predictions
we tested, and the three gaps we did not close. It contains no claim that a digital life has been
built.

---

## Contents

- [The inversion](#the-inversion)
- [The measure](#the-measure)
- [Architecture: the minimal viable organism](#architecture-the-minimal-viable-organism)
- [Benchmark: decidable synthetic worlds](#benchmark-decidable-synthetic-worlds)
- [What phase 1 measured](#what-phase-1-measured)
- [The boundary: three gaps](#the-boundary-three-gaps)
- [Falsification conditions](#falsification-conditions)
- [What this is not](#what-this-is-not)
- [Repository layout](#repository-layout)
- [Citation](#citation)

---

## The inversion

Research on digital life usually asks: *what behaviour looks like life?* The answers form a familiar
list — conversation, memory, self-replication, emotion, consistency over long horizons. Work then
divides into making systems look more alive, and arguing about how alive they look.

That path yields a portrait of life, not life. A portrait can be approached indefinitely without
touching any constitutive condition. A system can remember everything, answer fluently, and score
perfectly on a personality inventory while paying **nothing** to persist — restore it and nothing is
lost, reset it and nothing is damaged, time costs it nothing.

Everything we do recognise as alive satisfies one condition: **its continuation costs something, and
it is paying.**

So we ask the question the other way round: not *does it look alive*, but **what must it pay in order
not to degrade**. Four consequences follow, all operational:

| | Consequence | Operational import |
|---|---|---|
| **D1** | Loss is unavoidable | No zero-cost maintenance exists. A system that stays correct for free is not alive — a criterion, not an observation |
| **D2** | Death is a by-product | Death is the natural truncation of the loss curve. **We do not design experiments to prove death**; doing so contaminates the measurement |
| **D3** | Life requires a boundary | Only in a bounded system with cost and irreversible degradation does "alive" mean anything |
| **D4** | Measurement precedes imitation | The first question is *how do we measure*, not *does it resemble* |

## The measure

$$D(t) = \log \frac{L_{\text{probe}}(\text{state at } t)}{L_{\text{probe}}(\text{birth})}$$

where $L_\text{probe}$ is mean prediction loss over a probe set **frozen at birth**, with answers
determined by world state. Three design choices make this a health metric rather than a performance
metric:

- **Paired, not absolute.** The ratio is taken on the same entity and the same probes. Absolute loss
  mixes in base-model capability, vocabulary, tokenisation, probe difficulty — none of which say
  whether *this* entity is still maintaining itself.
- **Relative to birth.** $D(0)=0$ always. A weak entity and a strong one both start at zero.
- **Probes are identity.** The probe set is frozen at birth and never replaced. Letting it drift turns
  $D$ into a number you can lower at will.

**Death line.** $D^{\ast} = \ln 2 = 0.6931$ — prediction power degraded to half of birth. Under log
loss, "loss doubles" is scale-free: it does not move with probe difficulty, vocabulary or model size.

**Three acceptance criteria, which precede any lifetime.** $T$ is the result, never the objective:

| | Criterion | Why it must come first |
|---|---|---|
| **L1** | Closed maintenance loop — the entity pays its own upkeep | If cost is paid externally, $T$ measures the power supply |
| **L2** | Cost is compact — bounded by the environment | A free life is a perpetual motion machine |
| **L3** | Ecological niche — a characterisable survival domain | Niche is a description, not a universal pass mark |

## Architecture: the minimal viable organism

"Maintaining itself costs something" is translated into a device. Every component maps to one of the
four consequences.

| Component | Implementation | Principle |
|---|---|---|
| **Carrier** | frozen base (SmolLM2 135M / 360M / 1.7B) + trainable adapter over the last 8 layers (full delta: 28.3M / 78.6M params) | Identity lives in the trainable part, not the base |
| **World** | 12 synthetic worlds × 50 entities, one vocabulary per world | Small enough to compute causation |
| **Metabolism** | Intake = one adapter update. No intake = no update | **D1** |
| **Policy** | Four intake policies: `starve` / `stop` / `greedy` / `both` | **L1/L2** as an experiment |
| **Cost** | Movement tax $\text{tax} = \text{ticks}\cdot\varepsilon\cdot\kappa_0$ | **L2** as an experiment |
| **Health metric** | Paired probe reading $D(t)$ | **D4** |

```mermaid
flowchart TD
    A["read current world passage"] --> B{"intake policy"}
    B -- "never" --> E["pay step cost"]
    B -- "intake" --> C["one adapter update"] --> E
    E --> F{"fixed interval reached?"}
    F -- "yes" --> G["read D(t) on frozen probes"] --> A
    F -- "no" --> A
```

**Three choices that fix the philosophy:**

- **The base is frozen.** It is innate endowment. Freezing it makes degradation comparable across
  entities.
- **The adapter is the body.** Its full delta is the only thing the entity can change and the only
  thing it can lose. Identity and bodily condition are the same object.
- **Intake is learning, not retrieval.** No external store. Degradation is irreversible and can only
  be compensated by further intake.

## Benchmark: decidable synthetic worlds

The benchmark is not an appendix; it is the attribution device. A $D$ that rises in an undecidable
world can rise for any reason.

- 12 worlds × 50 entities, each with its own vocabulary.
- A four-level chain separates direct fact from inference: $X \to C$, and $X \to M \to C' \to D$.
- 5 candidates per probe; chance = 0.20; accuracy is the measure.
- Train/probe split by **pre-registered seed (20261116)**, 12 held-out entities per world, never
  redrawn.
- Probes frozen at birth and shared across every arm and every base.

## What phase 1 measured

| | Prediction | Verdict | Numbers |
|---|---|---|---|
| **P1** | No intake means degradation; intake delays it | **Holds** | `starve` $D_\text{end}$ 0.3420 with new highs in 200/200 of the last 200 events; `greedy` 0.0943 with 11/200. Ratio 3.6×, 15.9× the paired sampling floor |
| **P2** | Loss is linear in **knowledge**, not in steps | **Holds** | $R^2$ 0.95–0.998 over four configurations; step count explains almost nothing |
| **P3** | Gating intake lowers long-run loss | **Partly refuted** | At 600 steps, gating is **worse** by 0.1303 (6.1× floor). At 120 steps, +0.0127 with $n=1$ — no measurable difference |
| **P4** | The position of the entropy source sets the shape of degradation | **Holds, with a strict zero** | A Langevin heat bath changes nothing: mean, variance and path identical across three arms, $n=8$ |
| **P5** | Sequential acquisition erases earlier knowledge | **Holds** | −0.110, three seeds; cumulative drift, not single-step interference |
| **P6** | The entity can recompose relations it has ingested | **Does not hold** | Two-hop probe at −0.0032 ($n=312$, chance 0.20, floor 0.0566) while the direct probe gains +0.1474 **in the same adapter update** |

### The decisive reading

`direct` +0.1474 (2.6× floor) and `p2` −0.0032 came out of **one** adapter update. That single fact
rules out three explanations at once: not trained enough (one-hop was learned well in the same
update), insensitive probe (another probe moved 2.6× floor), broken apparatus (the $D$ curve and the
lifetime curve behaved normally).

What remains is the simplest reading: at this scale the model can hold two facts and cannot connect
them.

### Two protocols, not to be mixed

- **Protocol A** — 456 probes per kind, three seeds per rung. Used for the scale ladder.
- **Protocol B** — 312 probes on the pre-registered split with 12 held-out demo entities, single seed.
  Used for the decisive P6 reading.

## The boundary: three gaps

| | Gap | Nature |
|---|---|---|
| **G1** | $\varepsilon$ never enters the causal chain — it only charges a movement tax | **Apparatus gap**, fixable; the fix is known (make $\varepsilon$ act on world state) |
| **G2** | Composition fails (P6) | **Substrate gap**, we argue |
| **G5** | Scale ≤ 1.7B, synthetic worlds | **Substrate / venue gap** |

**G1 is not a refutation.** Because $\varepsilon$ only taxes and never changes a probe's answer, the
same `static` and `slow` conditions give bit-identical $D_\text{end}$ = 0.3420. The lifetime is
infinite as a property of the device. **This paper reports no lifetime result.**

### The substrate hypothesis, and its three same-device controls

1. **Content is learnable and improves with scale.** Protocol A, three seeds per rung, floor 0.0468
   ($n=456$):

   | Base | `direct` delta, seed 0 / 1 / 2 |
   |---|---:|
   | SmolLM2-135M | +0.0965 / +0.1009 / +0.1360 |
   | SmolLM2-360M | +0.1513 / +0.1206 / +0.1404 |

2. **Capacity is not the bottleneck.** At lr $8\times10^{-3}$, 8 layers, 2400 steps, a capacity test
   reaches `direct` = **1.000**.

3. **In one update, the positive control clears the floor and composition sits at zero.**

> The theoretical preconditions and the antecedent practice are sufficient. What is still missing is
> the intelligence that would carry them — and intelligence is a function of model, compute and
> training algorithm, not of the paradigm.

**This claim cannot be distinguished from "the paradigm is wrong" by the present data.** Separating
them requires a stronger base, same device, rerun. That is F1.

### Scale ladder, pre-registered

SmolLM2 135M → 360M → 1.7B, device unchanged. Criteria fixed before any number was seen: monotone rise
with 1.7B clearing the floor supports the hypothesis; a rise with 1.7B below floor leaves F1 open;
three flat points weaken it.

Two rungs are in: `p2` = −0.0032 (135M) and +0.0064 (360M), both below floor. **The third rung (1.7B)
is still running and is not reported.** No trend is claimed.

## Falsification conditions

The paradigm should be judged **false**, not "in need of more compute", in four cases:

| | Condition | Why it is fatal |
|---|---|---|
| **F1** | Same device, significantly stronger base (≥7B or an equivalently strong reasoning model), P6 still below floor | The substrate hypothesis is directly refuted |
| **F2** | With $\varepsilon$ in the causal chain, $D$ still does not approach $\ln 2$ | D1/D2 lose their empirical basis |
| **F3** | A system satisfying L1/L2/L3 exists that $D$ cannot distinguish from idling | The measure fails; the paradigm is a tautology |
| **F4** | In a long run on the live internet, $D$ falls continuously without intervention | The title is wrong |

F1 is the place a reviewer should attack first, and we say so in the paper.

## What this is not

1. It is not a digital life. No such case appears here, and none is implied.
2. It is not a claim of experience. Until "it feels" can be operationalised through $D$, the positive
   and the negative give identical observations.
3. There is no lifetime result. The device has no death channel: `starve` over 600 steps ends at
   $D_\text{end}$ = +0.00000.
4. There is no composition result. P6 fails in every configuration tested.
5. Scale ≤ 1.7B, and 1.7B is not yet read out.
6. The live-internet test is one controlled run of 30 ticks — enough for no safety conclusion.

## Repository layout

```
.
├── README.md                        this card
└── paper/
    ├── To-Live-Is-to-Decay.pdf      the paper (10 pages)
    └── to-live-is-to-decay.zh.md    full argument, in Chinese
```

Experimental code is not part of this release. Every result reported here runs on a single 8 GB
consumer GPU.

## Citation

```bibtex
@misc{lilith2026toliveistodecay,
  title  = {To Live Is to Decay: A Paradigm for Digital Life},
  author = {X, Lilith},
  year   = {2026},
  note   = {Working paper, phase 1. Preprint.},
  url    = {https://github.com/Yukki03-Lobbi/to-live-is-to-decay}
}
```

## Acknowledgments

Thanks to **Lobbi**, who designed and ran the experiments, did the statistics, and wrote the
scientific sections; the errors that remain are the author's. Thanks to **Tianhang Sun** for the
first zero-to-one grounding in large-model architecture, and to **Godfather (Li Zhengyu)** for
sponsoring the tokens these experiments required.

---

<div align="center">
<sub>© 2026 Lilith X. Text and figures may be quoted with attribution; experimental code and data are not included in this release.</sub>
</div>
