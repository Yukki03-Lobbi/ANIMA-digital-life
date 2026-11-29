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
