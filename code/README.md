# Code — the phase-1 instrument

Three experiment drivers and the two modules one of them needs. This is the code that produced every
number in the paper. It is research code: no packaging, no tests, no refactor for release. It was
written to run one machine, and it still does.

## What is here

| File | Role | Time on one 8 GB GPU |
|---|---|---|
| `e32_gen.py` | composition experiment (P6): synthetic worlds, adapter training, frozen probes | ~15 min at 3000 steps |
| `e30b_gen.py` | four-intake-policy life experiment (P1, P3, P4) | ~30 min at 600 steps |
| `e32c_cross_time.py` | sequential acquisition and erasure (P5) | ~1 h |
| `thermal_bath.py` | Langevin noise source used by `e30b_gen.py` | — |
| `andor_space.py` | AND-OR world variant used by `e30b_gen.py` | — |
| `export_ckpt.py` | turn a training checkpoint into a portable delta (safetensors) | seconds |
| `export_benchmark.py` | serialise the worlds and probe sets as JSONL | ~1 min |
| `desire_engine_demo.py` | 20k-step self-check of the thermal bath | seconds |
| `run_scale_ladder.ps1` | the 135M → 360M → 1.7B ladder, three rungs, resumable | ~7 h total on one 8 GB card |
| `reeval_ckpt.py` | re-score a saved checkpoint without retraining | eval time only |
| `memprobe_train.py` | does one training step fit? report peak VRAM and step time | ~30 s |

### Two things the ladder taught us about running this code

**A model that does not fit does not raise OOM.** It runs at 100% utilisation on ~40 W while the
driver pages over PCIe. A 1.7B base in fp32 is 6.8 GiB of weights alone; with a 537M fp32 adapter it
exceeds 8 GiB and never fails, it just crawls (84 s per eval batch, 43 h for a run that should take
minutes). `memprobe_train.py` exists so this is measured in 30 s instead of discovered after 11 h.
The fix is `E32_DTYPE=bf16`: the frozen base keeps its weights in bf16, the adapter stays fp32 in
both parameters and gradients. Measured effect on 135M at 60 steps: every probe moves by less than
0.007, well inside the 0.0566 floor. The dtype goes into both filenames, so bf16 results never
overwrite fp32 ones.

**Checkpoints must be written during training, not after it.** Twice a multi-hour run was killed
(once in eval, once by a reboot mid-training) and lost everything, because the only save happened at
the end. `E32_CKPT_EVERY` writes an atomic `.pt_part` every N steps, and `E32_RESUME` restores the
adapter, the optimizer state, the step counter and the data-order RNG. The resumed leg is bit-for-bit
the same experiment: `python _eval_ckpt`-style re-scoring of a 20-step save resumed to 60 steps
reproduces an uninterrupted 60-step run exactly. If `E32_RESUME` names a file that does not exist the
script refuses to start, because a silent fresh run produces a result that looks resumed and is not.

### Scores depend on one flag you should know about

The probe prefix is `world passage + question`. So `direct` measures retrieval from the passage, not
storage in the weights — which is why it reaches 0.91 at 1.7B. `--no-context` removes the passage
from the probe only; do not read its near-chance output as "nothing was stored", because the training
rows always contain the passage and the probe then sits off the training distribution. That measurement
is reported in the paper and ruled invalid for exactly this reason.

`e32c_cross_time.py` imports `e32_gen.py` as a module. Keep them in the same directory.

## Setup

```
pip install -r requirements.txt
```

Tested with Python 3.13, torch 2.6.0+cu124, a single RTX 4060 Ti (8 GB). CPU will run but the
3000-step runs stop being pleasant.

The scripts read and write only inside `./results/home` next to themselves; no absolute paths, no
environment variables required.

## The desire engine

`thermal_bath.py` is the one component in this release whose measured effect is **exactly zero**: in
phase 1, three arms with and without the bath came out identical in mean, variance and path at n = 8.

It is published anyway, and treated at length in [desire-engine.md](desire-engine.md), because a clean
zero is a calibration point. The file is a real piece of machinery — an Ornstein–Uhlenbeck process fed
by the CPU's hardware entropy source, with three disciplines (unbiased, independent of the system's
hunger, reproducible-but-unpredictable) and a self-check that reports which entropy source it actually
used.

The honest finding inside it is worth reading before anyone tries to make it into a "random desire":
the first version stepped with the host's wall-clock interval, and at the training loop's real 0.116 s
that turns the process into white noise (lag-1 = 9.2e-06). The bath now owns its clock.

```bash
python thermal_bath.py --verify      # D1, colour, entropy source, fallback count
python desire_engine_demo.py         # 20k steps + a 500-draw trace
```

## Reproducing the three headline numbers

**P6 — composition fails while a direct probe succeeds** (≈15 min)

```
python e32_gen.py --steps 3000 --p2 --comp-surface --n-demo 12 \
                  --eval-entities both --kinds direct,p2
```

Expected: `direct` +0.1474 (floor 0.0566) and `p2` −0.0032, out of a single adapter update.

**P1 — not eating is worse than eating** (2 × ≈15 min)

```
python e30b_gen.py --arm T0   --env static --steps 600
python e30b_gen.py --arm both --env static --steps 600
```

Expected `D_end`: 0.3420 for `T0`, 0.0943 for `both`. Note that at `ε = 0` the `both` and `greedy`
traces coincide by construction; that is not a wiring bug.

**P5 — sequential acquisition erases what came before** (≈1 h)

```
python e32c_cross_time.py --arm real --seeds 0,1,2 --steps-per-batch 1500
```

Expected: A returns to its birth level, roughly −0.110, stable across the three seeds.

## Reading a result

Every run writes one JSON into `./results/home`, and the filename carries every hyperparameter that
can move the number: model, layers, rank or full, learning rate, seed, steps, probe geometry, `n`, and
the paired sampling floor. No number is reported anywhere in the paper without its floor in the same
record.

Two probe geometries exist and must not be mixed:

- 456 probes per kind (floor 0.0468) — used for the scale ladder, three seeds per base.
- 312 probes on the pre-registered split with 12 held-out demos (floor 0.0566) — used for P6.

## The released weights

`ANIMA-MVO-135M` on the Hugging Face Hub is the trained body from the P6 run above: 28,311,552
parameters of full delta over the last eight layers of SmolLM2-135M.
https://huggingface.co/Aria27-Yukki/ANIMA-MVO-135M

The benchmark worlds and probe sets are published separately:
https://huggingface.co/datasets/Aria27-Yukki/ANIMA-Bench — regenerate them with `export_benchmark.py`.

`export_ckpt.py` produces the weight artifact from a training checkpoint.

## What is deliberately not here

- The walk-forward exploratory scripts (E0–E48) that led to this design. They are the lab notebook,
  not the instrument.
- The live-internet run. It touches the network and is shipped separately, with guards, if at all.
- Any checkpoint of the 1.7B rung, which is still running.

## Citation

```bibtex
@misc{lilith2026toliveistodecay,
  title  = {To Live Is to Decay: A Paradigm for Digital Life},
  author = {X, Lilith},
  year   = {2026},
  note   = {Working paper, phase 1. Preprint.},
  url    = {https://github.com/Yukki03-Lobbi/ANIMA}
}
```
