# The desire engine (thermal bath)

`thermal_bath.py` is the component we hoped would give the entity something like a *mood*: an
endogenous, physically sourced variability that is not derived from the objective, so that whatever
it does next is not fully explained by the thing we told it to maximise.

It is published because it is a genuinely useful piece of machinery with a clean, honest failure
recorded against it. **In phase 1 it had no measurable effect at all.** Three arms — none, bath,
bath with a different σ — came out identical in mean, variance and path at n = 8. Not "small effect".
Zero.

That zero is worth keeping. It is the calibration point for anyone who wants to build the version
that does something.

## What it is

An Ornstein–Uhlenbeck process driven by the CPU's hardware entropy source and a clock the entity
owns:

```
W_{t+1} = a·W_t + b·ξ_t
a = exp(-θ·dt)
b = sqrt( (σ² / (2θ)) · (1 - a²) )
```

- `ξ` comes from `RDSEED` (or `RDRAND`), read through hand-assembled machine code, with `os.urandom`
  as a recorded fallback.
- `dt` is *the bath's own* fixed step, not the host's wall-clock interval.
- `θ` sets the memory length (small θ = coloured, mood-like drift), `σ` the amplitude.

The exact discrete update is used, not Euler, so the process is stable for any `dt` and its
stationary variance is `σ²/(2θ)` by construction.

## Why it takes two ingredients

**Hardware entropy alone** is white: delta-correlated kicks with no memory. That is a series of hammer
blows, not a bath.

**A clock alone** is deterministic: feed `perf_counter` into a hash and you get reproducible
pseudo-randomness, which is zero-temperature in the only sense that matters — the same binary produces
the same trajectory twice.

Real thermal noise is neither. It is coloured on a timescale τ and its amplitude is set by
temperature. Hence OU: physical randomness for `ξ`, a declared physical step for `dt`.

## Three disciplines

| | Discipline | Why |
|---|---|---|
| **D1** | Unbiased — stationary mean is zero, no drift term | A drift term is a preference in disguise |
| **D2** | Independent of hunger — θ and σ are constants of the run, never functions of `D` | If the bath grew as the system starved, it would be a thermostat, i.e. a reward wearing noise |
| **D3** | Reproducible but unpredictable — every draw is logged, so a run can be replayed from the log, yet no two runs are the same | Individual history stays unique, the audit trail stays complete |

`verify_independence()` is the real test of D2: it correlates the bath with the system's actual state
and refuses to certify above |r| = 0.1.

## The audit that changed the design

The first version stepped with the true wall-clock interval. Self-check at `dt = 0.001` gave lag-1
autocorrelation 0.906 — a properly coloured bath. The real training loop ran at `dt ≈ 0.116`, which
gives `exp(-11.6) = 9.2 × 10⁻⁶` — white noise.

So the "coloured bath" existed only in the self-check. Worse, `dt` was set by how fast the host
happened to run, so changing GPU, batch size or probe count silently changed the bath's statistics,
which violates D2 in spirit even when the code looks clean.

**Fix: the bath owns its clock.** `dt` is a fixed constant of the run; wall time is recorded
separately for audit and never enters the recurrence. The lifetime of an entity should not depend on
how fast the machine it runs on happens to be.

## What a real stochastic desire engine would need

The bath currently produces a state that nothing reads. Four requirements separate a noise generator
from a desire:

1. **Something must consume `w`.** A decision — intake, exploration, stopping — has to depend on it.
2. **It must cost something.** Free variability cannot express a desire. Desire is displaced
   allocation under a budget; if `w` can be indulged at zero cost, it is decoration.
3. **It must be able to be wrong.** The entity has to be able to act against its own maintenance and
   pay in `D`. A preference that can never hurt is not a preference.
4. **It must be scored on L1/L2/L3, not on reward.** The moment the bath is tuned to improve a number,
   it is a thermostat with a longer name.

Three couplings worth trying, cheapest first:

**(a) Exploration temperature.** `w` sets the randomness of intake-policy selection. Cheap, bounded,
easy to control against a fixed-σ baseline. Tests only requirement 1.

**(b) Bounded bias on the intake score.** `w` shifts which passage the entity eats, with the shift
bounded by remaining budget. Introduces requirement 2: eating a passage you did not need still costs
the step, and the cost is real.

**(c) Depletion coupling.** A conserved internal quantity is spent when the entity follows `w`;
`σ` falls as it depletes and recovers when it intakes. This is the closest thing to a drive: the
entity's own variability becomes a resource, and the resource becomes the thing at stake.

## How to falsify a successor

Pre-register before touching the number: same device, same seeds, same compute, bath-coupled policy
against a **fixed-σ control**. If the coupled version cannot be distinguished from the control on any
of the six predictions, the engine is ornament, and should be reported as such rather than tuned until
it looks alive.

## Running it

```bash
python code/thermal_bath.py --verify        # D1/D2/colour/number of fallback draws
python code/desire_engine_demo.py           # 20k steps, writes a trace + a summary JSON
```

The self-check prints the entropy source it actually used (`rdseed`, `rdrand`, or `os_urandom`) and
the number of fallback draws, so a run that silently lost hardware entropy cannot pass unnoticed.

## Platform note

The `RDSEED`/`RDRAND` path is x86-64 and Windows-only: it allocates executable memory through
`kernel32.VirtualAlloc` and jumps into hand-assembled instructions. On other platforms the class falls
back to `os.urandom` and reports `source = "os_urandom"`. That is a kernel CSPRNG — unpredictable, not
physical. The distinction matters for what the bath *is*, so it is reported rather than hidden.
