# -*- coding: utf-8 -*-
"""Run the thermal bath for 20,000 steps and report what it actually is.

What is checked: unbiasedness (D1), stationary variance against theory, lag-1
autocorrelation against the value implied by the declared dt, and the entropy
source actually used. D2 (independence from the system's hunger) cannot be
tested here, because it needs the run's own D trace; pass a driver to
thermal_bath.verify() to test it properly.

Usage:
    python desire_engine_demo.py [n]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from thermal_bath import ThermalBath, verify  # noqa: E402


def main(n=20000):
    rec = verify(n=n, sigma=0.01, theta=1.0, dt=1.0, verbose=True)

    bath = ThermalBath(sigma=0.01, theta=1.0, dt=1.0)
    trace = [bath.step() for _ in range(500)]
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "home")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "desire_engine_trace.json"), "w", encoding="utf-8") as f:
        json.dump({"dt": bath.dt, "sigma": bath.sigma, "theta": bath.theta,
                   "source": bath.hw.source,
                   "trace": [round(v, 6) for v in trace]}, f)

    checked = {k: v for k, v in rec["pass"].items() if v is not None}
    failed = [k for k, v in checked.items() if not v]
    print("\nsource      :", bath.hw.source)
    print("fallbacks   :", rec["fallback_draws"])
    print("trace       : 500 draws ->", os.path.join(out, "desire_engine_trace.json"))
    print("verdict     :", "every measurable check passes"
          if not failed else "FAILED: " + ", ".join(failed))
    print("D2          : not tested here; it needs the run's D trace as a driver")
    print("\nthe audit number worth remembering: at the training loop's real interval")
    print("(dt ~ 0.116 s) the same recurrence gives lag-1 = 9.2e-06, i.e. white noise.")
    print("That is why the bath owns its own clock.")
    print("\nremeasure the effect in the experiment with:")
    print("  python e30b_gen.py --arm both --env slow --steps 600 --bath-sigma 0.01")
    print("  (phase 1 found no effect at n=8; see code/desire-engine.md)")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20000)
