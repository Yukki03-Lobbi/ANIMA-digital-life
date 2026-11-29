<div align="center">

# ANIMA — Native Digital Life

**Phase 1.** A paradigm for building digital life, the instrument that runs it, and the results —
including the ones that went against us.

[![arXiv](https://img.shields.io/badge/arXiv-pending-lightgrey)](.) [![Model](https://img.shields.io/badge/%F0%9F%A4%97-model-ffd21e)](https://huggingface.co/Aria27-Yukki/ANIMA-MVO-135M) [![Benchmark](https://img.shields.io/badge/%F0%9F%A4%97-benchmark-orange)](https://huggingface.co/datasets/Aria27-Yukki/ANIMA-Bench) [![Dataset](https://img.shields.io/badge/%F0%9F%A4%97-dataset-yellow)](https://huggingface.co/datasets/Aria27-Yukki/to-live-is-to-decay) [![Paper](https://img.shields.io/badge/paper-PDF-b31b1b)](paper/To-Live-Is-to-Decay.pdf)

<img src="promo/anima-promo.png" alt="ANIMA — To Live Is to Decay" width="100%">

</div>

> **Everything that lives will die. We define birth from the curve of that death.**

The paper is *To Live Is to Decay*. ANIMA is the project that paper comes from: an attempt to build a
digital entity that must **pay** to keep itself from degrading, and to measure that payment instead of
arguing about how alive it looks.

Phase 1 is finished and reported in full. It produced a working measurement device, six tested
predictions (four hold, one refuted, one fails), and three gaps we did not close. It produced no
digital life, and we do not claim otherwise.

---

## Quick start

```bash
pip install -r code/requirements.txt

# the decisive negative result: composition fails while direct recall succeeds (~15 min, 8 GB GPU)
python code/e32_gen.py --steps 3000 --p2 --comp-surface --n-demo 12 \
                       --eval-entities both --kinds direct,p2

# not eating is worse than eating (~30 min)
python code/e30b_gen.py --arm T0   --env static --steps 600
python code/e30b_gen.py --arm both --env static --steps 600
```

Expected: `direct` +0.1474 against a 0.0566 floor, `p2` −0.0032 in the same update; `D_end` 0.3420
versus 0.0943. Every run writes one JSON carrying all hyperparameters and its own sampling floor.

The trained body behind the first number is on the Hub:
[**ANIMA-MVO-135M**](https://huggingface.co/Aria27-Yukki/ANIMA-MVO-135M) — 28,311,552 parameters of
full delta over the last eight layers of SmolLM2-135M.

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
determined by world state.

- **Paired, not absolute.** Same entity, same probes. Absolute loss mixes in base-model capability,
  vocabulary, tokenisation, probe difficulty — none of which say whether *this* entity is still
  maintaining itself.
- **Relative to birth.** $D(0)=0$ always — birth *is* the zero point of the curve. A weak entity and a strong one both start at zero.
- **Probes are identity.** The probe set is frozen and never replaced. Letting it drift turns $D$ into
  a number you can lower at will.

**Death line.** $D^{\ast} = \ln 2 = 0.6931$ — predictive power halved. Under log loss, "loss doubles"
is scale-free: it does not move with probe difficulty, vocabulary or model size.

**Three acceptance criteria, which precede any lifetime.** $T$ is the result, never the objective:

| | Criterion | Why it must come first |
|---|---|---|
| **L1** | Closed maintenance loop — the entity pays its own upkeep | If cost is paid externally, $T$ measures the power supply |
| **L2** | Cost is compact — bounded by the environment | A free life is a perpetual motion machine |
| **L3** | Ecological niche — a characterisable survival domain | Niche is a description, not a universal pass mark |

## Architecture: the minimal viable organism

| Component | Implementation | Principle |
|---|---|---|
| **Carrier** | frozen base (SmolLM2 135M / 360M / 1.7B) + full-delta adapter over the last 8 layers (28.3M / 78.6M params) | Identity lives in the trainable part, not the base |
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

Three choices fix the philosophy:

- **The base is frozen.** It is innate endowment. Freezing it makes degradation comparable across
  entities.
- **The adapter is the body.** Its full delta is the only thing the entity can change and the only
  thing it can lose. Identity and bodily condition are the same object.
- **Intake is learning, not retrieval.** No external store. Degradation is irreversible and can only
  be compensated by further intake.

## Benchmark

The benchmark is the attribution device. A $D$ that rises in an undecidable world can rise for any
reason.

- 12 worlds × 50 entities, each with its own vocabulary.
- Four-level chain separating direct fact from inference: $X \to C$, and $X \to M \to C' \to D$.
- 5 candidates per probe; chance 0.20.
- Train/probe split by pre-registered seed (20261116), 12 held-out entities per world, never redrawn.
- Probes frozen at birth, shared across every arm and every base.

## What phase 1 measured

| | Prediction | Verdict | Numbers |
|---|---|---|---|
| **P1** | No intake means degradation; intake delays it | **Holds** | `starve` $D_\text{end}$ 0.3420, new highs in 200/200 of the last 200 events; `greedy` 0.0943, 11/200. Ratio 3.6×, 15.9× the paired floor |
| **P2** | Loss is linear in **knowledge**, not in steps | **Holds** | $R^2$ 0.95–0.998 over four configurations |
| **P3** | Gating intake lowers long-run loss | **Partly refuted** | At 600 steps, gating is **worse** by 0.1303 (6.1× floor). At 120 steps, +0.0127 with $n=1$ — no measurable difference |
| **P4** | The position of the entropy source sets the shape of degradation | **Holds, with a strict zero** | A Langevin heat bath changes nothing: mean, variance and path identical across three arms, $n=8$ |
| **P5** | Sequential acquisition erases earlier knowledge | **Holds** | −0.110, three seeds; cumulative drift, not single-step interference |
| **P6** | The entity can recompose relations it has ingested | **Does not hold** | Two-hop probe −0.0032 ($n=312$, chance 0.20, floor 0.0566) while the direct probe gains +0.1474 **in the same update** |

### The decisive reading

`direct` +0.1474 (2.6× floor) and `p2` −0.0032 came out of **one** adapter update. That single fact
rules out three explanations at once: not trained enough (one-hop was learned well in the same
update), insensitive probe (another probe moved 2.6× floor), broken apparatus (the $D$ curve behaved
normally).

What remains is the simplest reading: at this scale the model can hold two facts and cannot connect
them.

### Two protocols, not to be mixed

- **Protocol A** — 456 probes per kind, three seeds per rung, floor 0.0468. Used for the scale ladder.
- **Protocol B** — 312 probes on the pre-registered split with 12 held-out demos, single seed, floor
  0.0566. Used for the decisive P6 reading.

## The boundary: three gaps

| | Gap | Nature |
|---|---|---|
| **G1** | $\varepsilon$ never enters the causal chain — it only charges a movement tax | **Apparatus gap**, fixable; the fix is known |
| **G2** | Composition fails (P6) | **Substrate gap**, we argue |
| **G5** | Scale spans 135M–1.7B, synthetic worlds | **Venue gap** |

**G1 is not a refutation.** Because $\varepsilon$ only taxes and never changes a probe's answer, the
`static` and `slow` conditions give bit-identical $D_\text{end}$ = 0.3420. The lifetime is infinite as
a property of the device. **This paper reports no lifetime result.**

### The substrate hypothesis

1. **Content is learnable and improves with scale.** Protocol A, three seeds per rung, floor 0.0468:
   SmolLM2-135M +0.0965 / +0.1009 / +0.1360; SmolLM2-360M +0.1513 / +0.1206 / +0.1404.
2. **Capacity is not the bottleneck.** At lr $8\times10^{-3}$, 8 layers, 2400 steps, a capacity test
   reaches `direct` = **1.000**.
3. **In one update, the positive control clears the floor and composition sits at zero.**

> The theoretical preconditions and the antecedent practice are sufficient. What is still missing is
> the intelligence that would carry them — and intelligence is a function of model, compute and
> training algorithm, not of the paradigm.

**This claim cannot be distinguished from "the paradigm is wrong" by the present data.** Separating
them requires a stronger base, same device, rerun — falsification condition F1.

### Scale ladder, pre-registered, now read in full

SmolLM2 135M → 360M → 1.7B, device unchanged (bf16 base, fp32 adapter on all three rungs).
Floor 0.0566 at $n=312$.

| Base | adapter | `direct` | Δ | `p2` | Δ |
|---|---:|---|---:|---|---:|
| 135M | 28.3M | 0.2051 → 0.3462 | **+0.141** | 0.2019 → 0.1987 | **−0.0032** |
| 360M | 78.6M | 0.2147 → 0.4295 | **+0.2147** | 0.2212 → 0.2244 | **+0.0032** |
| 1.7B | 537M | 0.2660 → 0.9103 | **+0.6442** | 0.2468 → 0.2436 | **−0.0032** |

Two lines, opposite verdicts. `direct` rises monotonically and 1.7B clears the floor by an order of
magnitude — but that establishes retrieval, not storage: the probe prefix contains the world text.
`p2` stays within ±0.0032 at all three rungs, far below the floor, across a 7.5× span in parameters.
By the criterion fixed before any number was seen, that is the **third** row: the substrate hypothesis
is weakened. We do not read this as confirmation of the substrate explanation.

## Falsification conditions

| | Condition | Why it is fatal |
|---|---|---|
| **F1** | Same device, significantly stronger base (≥7B or an equally strong reasoning model), P6 still below floor | The substrate hypothesis is refuted outright |
| **F2** | With $\varepsilon$ in the causal chain, $D$ still does not approach $\ln 2$ | D1/D2 lose their empirical basis |
| **F3** | A system satisfying L1/L2/L3 exists that $D$ cannot distinguish from idling | The measure fails; the paradigm is a tautology |
| **F4** | In a long run on the live internet, $D$ falls continuously without intervention | The title is wrong |

F1 has partly fired, and this repository says so. The ladder above is that execution: `p2` at −0.0032,
+0.0032 and −0.0032 across three bases. That is the "composition failing regardless of scale" column,
but not at decisive strength — a 7.5× span is not "significantly stronger", and each rung has one seed.
The correct statement is a precursor, not a verdict.

## What this is not

1. It is not a digital life. No such case exists here and none is implied.
2. It is not a claim of experience. Until "it feels" can be operationalised through $D$, the positive
   and the negative give identical observations.
3. There is no lifetime result. The device has no death channel: `starve` over 600 steps ends at
   $D_\text{end}$ = +0.00000.
4. There is no composition result. P6 fails in every configuration tested.
5. Scale spans 135M to 1.7B with a single seed per rung; composition is flat across all three, but
   seed spread is not measured.
6. The live-internet test is one controlled run of 30 ticks — enough for no safety conclusion.

## Repository layout

```
.
├── README.md                         this page
├── code/                             the instrument
│   ├── e32_gen.py                    synthetic worlds, adapter, frozen probes (P6)
│   ├── e30b_gen.py                   four intake policies (P1, P3, P4)
│   ├── e32c_cross_time.py            sequential acquisition and erasure (P5)
│   ├── thermal_bath.py               Langevin noise source
│   ├── andor_space.py                AND-OR world variant
│   ├── export_ckpt.py                checkpoint → portable safetensors delta
│   ├── export_benchmark.py           worlds + probes → JSONL (the benchmark release)
│   ├── desire_engine_demo.py         20k-step self-check of the thermal bath
│   ├── run_scale_ladder.ps1          135M → 360M → 1.7B, resumable
│   ├── reeval_ckpt.py                re-score a checkpoint without retraining
│   ├── memprobe_train.py             does one training step fit? peak VRAM + step time
│   ├── desire-engine.md              the bath, its clean zero, and what a real one needs
│   └── README.md                     commands, expected numbers, caveats
└── paper/
    ├── To-Live-Is-to-Decay.pdf       the paper, 11 pages
    └── to-live-is-to-decay.zh.md     full argument, in Chinese
```

## Reproducing the ladder

```powershell
cd code
# 135M first: 7 minutes, and it tells you the whole pipeline works
python e32_gen.py --model HuggingFaceTB/SmolLM2-135M --steps 3000 --p2 `
  --comp-surface --n-demo 12 --eval-entities both --kinds direct,p2
# then 360M (~12 min) and 1.7B (~6 h) with E32_DTYPE=bf16
.\run_scale_ladder.ps1
```

The three rungs produce `…_cs_d12_evboth_p2_bf16.json` result files whose `delta_direct` and
`delta_p2` are the two rows of the ladder table in §6.4. The adapter checkpoints are 170 MB, 470 MB
and 3.2 GB respectively, so they are not redistributed; the seed, split seed (20261116) and step
count in every filename are enough to regenerate each one exactly.

Related: [model](https://huggingface.co/Aria27-Yukki/ANIMA-MVO-135M) ·
[benchmark](https://huggingface.co/datasets/Aria27-Yukki/ANIMA-Bench) ·
[dataset card](https://huggingface.co/datasets/Aria27-Yukki/to-live-is-to-decay) ·
[research page](https://yukki03-lobbi.github.io/anima-paradigm/)

## Citation

```bibtex
@misc{lilith2026toliveistodecay,
  title  = {To Live Is to Decay: A Paradigm for Digital Life},
  author = {X, Lilith},
  year   = {2026},
  note   = {Working paper, phase 1. Preprint.},
  url    = {https://github.com/Yukki03-Lobbi/ANIMA-digital-life}
}
```

## Acknowledgments

Thanks to **Lobbi**, who designed and ran the experiments, did the statistics, and wrote the
scientific sections; the errors that remain are the author's. Thanks to **Tianhang Sun** for the
first zero-to-one grounding in large-model architecture, and to **Godfather (Li Zhengyu)** for
sponsoring the tokens these experiments required.

---

<div align="center">
<sub>© 2026 Lilith X. Text and figures may be quoted with attribution. Code is released for
inspection and reproduction. No warranty of any kind.</sub>
</div>
