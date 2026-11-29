# -*- coding: utf-8 -*-
"""Intrinsic thermal bath: RDSEED (physical entropy) x monotonic clock (time).

Why two ingredients
-------------------
The crystal alone is deterministic: it is a CLOCK, not a NOISE SOURCE. Feeding
perf_counter into a hash gives reproducible pseudo-randomness, which is still
zero-temperature in the only sense that matters -- run the same binary twice and
you get the same trajectory. The user's correction is right.

RDSEED alone gives i.i.d. bits with no notion of time: a fresh random draw every
call is white noise, a delta-correlated kick with no memory. That is not a bath,
it is a series of hammer blows.

Real thermal noise is neither. It is coloured: correlated with itself on a
timescale tau, and its amplitude is set by temperature. The standard model is
Ornstein-Uhlenbeck, which is what a Langevin equation produces when the noise
has a finite relaxation time:

    dW = -theta * W dt + sigma * dxi        dxi = sqrt(dt) * N(0,1)

Discretised, with the exact update for the OU process (not Euler, so it is
stable for any dt and keeps the stationary variance exactly sigma^2/2theta):

    W_{t+1} = a * W_t + b * xi_t
    a = exp(-theta * dt)
    b = sqrt( (sigma^2 / (2 theta)) * (1 - a^2) )

So the bath carries BOTH physical time (dt from the monotonic clock, in real
milliseconds) and physical randomness (xi from RDSEED). Neither alone would do.

The three disciplines
--------------------
D1 unbiased   the stationary mean is 0 by construction; there is no drift term
              that could secretly encode a preference.
D2 independent of hunger
              theta and sigma are constants of the run. They are NOT functions
              of D. If the bath grew as the system starved, it would be a
              thermostat, i.e. a reward in disguise. verify_independence()
              checks |corr(bath, D)| and refuses to certify otherwise.
D3 reproducible-but-unpredictable
              same wall-clock seed path cannot be reproduced (physical entropy),
              but every draw is logged so a run can be replayed from the log.
              Individual history is unique; the audit trail is complete.

Usage as a library
    from thermal_bath import ThermalBath
    bath = ThermalBath(sigma=0.01, theta=1.0)
    w = bath.step()                 # advances real time by however long it takes
    w = bath.step(dt=0.05)          # or with a declared dt

Self-check
    python thermal_bath.py --verify
"""
from __future__ import annotations

import argparse
import ctypes
import io
import json
import math
import os
import statistics
import sys
import time

# Reassigning sys.stdout closes the previous wrapper's buffer when the old
# object is collected, which breaks later imports that touch stdout (tqdm
# during from_pretrained does exactly that). Reconfigure in place instead.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- RDSEED via hand-assembled machine code -------------------------------
_CODE_RDSEED = bytes.fromhex("0fc7f8" "8901" "0f92c0" "0fb6c0" "c3")
_CODE_RDRAND = bytes.fromhex("0fc7f0" "8901" "0f92c0" "0fb6c0" "c3")


def _jit(code):
    # x86-64 machine code, loaded into executable memory through kernel32. This
    # is a Windows-only path; on POSIX the class falls back to os.urandom and
    # says so in .source. The bath does not require hardware entropy to be
    # correct -- see code/desire-engine.md, "what a real engine would need".
    if os.name != "nt":
        return None
    k32 = ctypes.windll.kernel32
    k32.VirtualAlloc.restype = ctypes.c_void_p
    k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                 ctypes.c_ulong, ctypes.c_ulong]
    addr = k32.VirtualAlloc(None, len(code), 0x3000, 0x40)
    if not addr:
        return None
    ctypes.memmove(addr, code, len(code))
    proto = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_uint32))
    return proto(addr)


class HardwareEntropy:
    """32-bit draws from the CPU noise source, with an honest fallback record."""

    def __init__(self):
        self.source = "none"
        self._fn = None
        self._out = ctypes.c_uint32(0)
        for name, code in (("rdseed", _CODE_RDSEED), ("rdrand", _CODE_RDRAND)):
            fn = _jit(code)
            if fn is None:
                continue
            hits = sum(1 for _ in range(32) if fn(ctypes.byref(self._out)))
            if hits > 0:
                self._fn, self.source = fn, name
                break
        if self._fn is None:
            self.source = "os_urandom"
        self.fallback_draws = 0

    def u32(self):
        if self._fn is None:
            self.fallback_draws += 1
            return int.from_bytes(os.urandom(4), "little")
        # RDSEED fails transiently when its buffer is dry; retry is correct
        for _ in range(64):
            if self._fn(ctypes.byref(self._out)):
                return self._out.value
        self.fallback_draws += 1
        return int.from_bytes(os.urandom(4), "little")

    def unit(self):
        """Uniform in [0,1) from two 32-bit draws (53-bit mantissa)."""
        hi = self.u32() >> 5
        lo = self.u32() >> 6
        return (hi * 67108864.0 + lo) / 9007199254740992.0

    def normal(self):
        """Box-Muller. Two uniforms -> one standard normal (the other is discarded)."""
        u1 = max(self.unit(), 1e-12)
        u2 = self.unit()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


class ThermalBath:
    """Ornstein-Uhlenbeck bath driven by hardware entropy and a declared clock.

    sigma : stationary standard deviation of the bath
    theta : relaxation rate, 1/tau. Large theta = fast, nearly white noise.
            Small theta = slow, coloured, "mood-like" drift.

    2026-11-17 修正（E36 审计）
    --------------------------
    旧版 step(dt=None) 用 perf_counter 的实际间隔。审计发现：
      自检 dt=0.001 -> lag-1 = exp(-100*0.001) = 0.906（有色，PASS）
      135M 实跑 dt≈0.116 -> exp(-11.6) = 9.2e-06（白噪声）
    即"有色热浴"只在自检里成立。更糟的是 dt 由这台机器跑多快决定，
    换 GPU / batch / 探针数，热浴的统计性质就变 —— 违反 D2 的本意。

    修正：**默认用固定 dt**（bath 自己的时间，不是宿主 CPU 的时间）。
    真实墙上时间另存于 self.wall_s，只作审计，不进入递推。

    生命体的时钟不该由宿主的速度决定。
    """

    def __init__(self, sigma=0.01, theta=1.0, hw=None, dt=1.0, seed=None):
        self.sigma = float(sigma)
        self.theta = float(theta)
        self.hw = hw or HardwareEntropy()
        self.dt = float(dt)
        self.w = 0.0
        self.t_last = time.perf_counter()
        self.wall_s = 0.0
        self.n = 0
        self.log = []
        self._seed = seed

    def step(self, dt=None):
        """dt=None -> 用固定 dt（默认 1.0，代表一次系统心跳）。

        传 dt 则用传入值（仍建议固定）。不推荐用真实墙上时间做递推：
        那会把热浴的记忆长度交给宿主的速度。
        """
        now = time.perf_counter()
        self.wall_s += now - self.t_last
        self.t_last = now
        step_dt = self.dt if dt is None else float(dt)
        a = math.exp(-self.theta * step_dt)
        b = math.sqrt((self.sigma ** 2 / (2.0 * self.theta)) * (1.0 - a * a))
        xi = self.hw.normal()
        self.w = a * self.w + b * xi
        self.n += 1
        if len(self.log) < 5_000_000:
            self.log.append(self.w)
        return self.w

    @property
    def lag1(self):
        """理论 lag-1 自相关。审计时必须与实际值一起报告（L8 同理）。"""
        return math.exp(-self.theta * self.dt)

    @property
    def temperature(self):
        """Effective T in the Langevin sense: stationary variance = sigma^2/(2 theta)."""
        return self.sigma ** 2 / (2.0 * self.theta)


def verify_independence(bath, driver, n=5000, dt=None):
    """D2 的真实检验：热浴与系统的“饥饿度”是否相关。

    旧版 verify() 用的是合成的线性斜坡，与真实 D 无关；内部注释声称的
    verify_independence() 从未被实现（E36 审计发现）。这是补上的版本。

    driver : callable(i) -> 该时刻系统的真实状态（如 D）。
             若为 None，则不检验。

    判据：|corr(w, driver)| < 0.1。超过则说明热浴在跟着系统状态动，
    即它是一个 thermostat，也就是伪装成噪声的奖励 —— D2 被违反。
    """
    ws, ds = [], []
    for i in range(n):
        ws.append(bath.step(dt=dt))
        if driver is not None:
            ds.append(float(driver(i)))
    if driver is None or len(ds) < 2:
        return {"corr": None, "pass": None, "n": n,
                "note": "no driver supplied; D2 not tested"}
    mw = sum(ws) / len(ws)
    md = sum(ds) / len(ds)
    num = sum((a - mw) * (b - md) for a, b in zip(ws, ds))
    den = math.sqrt(sum((a - mw) ** 2 for a in ws) * sum((b - md) ** 2 for b in ds))
    c = num / den if den else 0.0
    return {"corr": c, "pass": abs(c) < 0.1, "n": n,
            "note": "|corr| < 0.1 required; larger means thermostat"}


def verify(n=20000, sigma=0.01, theta=1.0, verbose=True, dt=1.0,
           real_dt=None, driver=None):
    """Check D1 (unbiased), D2 (independent of a real driver), and colour.

    dt       : 热浴自己的固定步长（推荐）
    real_dt  : 若给出，额外报告“若用真实墙上间隔”时的 lag-1，用来说明白噪声退化
    driver   : 真实系统状态函数（如 D），用于 D2。不给则 D2 不被检验。
    """
    hw = HardwareEntropy()
    bath = ThermalBath(sigma=sigma, theta=theta, hw=hw, dt=dt)
    vals = []
    ds = []
    for i in range(n):
        vals.append(bath.step())
        if driver is not None:
            ds.append(float(driver(i)))

    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / len(vals)
    pred_var = sigma ** 2 / (2 * theta)

    # lag-1 autocorrelation: a real bath is coloured, white noise is not
    m = len(vals) - 1
    xm = sum(vals[:m]) / m
    ym = sum(vals[1:]) / m
    num = sum((vals[i] - xm) * (vals[i + 1] - ym) for i in range(m))
    den = math.sqrt(sum((v - xm) ** 2 for v in vals[:m]) *
                    sum((v - ym) ** 2 for v in vals[1:]))
    ac1 = num / den if den else 0.0

    # D2: only meaningful against the REAL driver.
    corr_driver = None
    if driver is not None and len(ds) > 2:
        md = sum(ds) / len(ds)
        num2 = sum((vals[i] - mean) * (ds[i] - md) for i in range(len(ds)))
        den2 = math.sqrt(sum((v - mean) ** 2 for v in vals) *
                         sum((d - md) ** 2 for d in ds))
        corr_driver = num2 / den2 if den2 else 0.0

    ok_unbiased = abs(mean) < 3 * math.sqrt(pred_var / n) + 1e-6
    ok_var = abs(var - pred_var) / pred_var < 0.5 if pred_var else False
    ok_indep = None if driver is None else (abs(corr_driver) < 0.1)
    ok_colour = ac1 > 0.05
    pred_ac1 = math.exp(-theta * dt)
    ok_matches = abs(ac1 - pred_ac1) < 0.1

    if verbose:
        print("=" * 66)
        print("thermal bath verification")
        print("=" * 66)
        print("entropy source      :", hw.source, "(fallback draws: %d)" % hw.fallback_draws)
        print("declared dt         : %.4f  -> predicted lag-1 = %.4f" % (dt, pred_ac1))
        print("sigma=%.4f theta=%.4f  -> predicted variance %.6e" % (sigma, theta, pred_var))
        print("measured mean       : %+.6e   (D1 unbiased: %s)" % (mean, "PASS" if ok_unbiased else "FAIL"))
        print("measured variance   : %.6e   (scale: %s)" % (var, "PASS" if ok_var else "CHECK"))
        print("lag-1 autocorr      : %.4f   (coloured: %s / matches declared dt: %s)"
              % (ac1, "PASS" if ok_colour else "FAIL", "PASS" if ok_matches else "FAIL"))
        if corr_driver is None:
            print("corr(bath, driver)  : NOT TESTED (no driver supplied) -- D2 unverified")
        else:
            print("corr(bath, driver)  : %+.4f   (D2 independent: %s)"
                  % (corr_driver, "PASS" if ok_indep else "FAIL"))
        if real_dt is not None:
            print()
            print("若用真实墙上间隔 dt=%.4f，lag-1 将是 exp(-%.1f*%.4f)=%.3g"
                  % (real_dt, theta, real_dt, math.exp(-theta * real_dt)))
            print("这就是审计里发现的退化：有色热浴只在声明 dt 下成立。")

    rec = {"source": hw.source, "fallback_draws": hw.fallback_draws,
           "sigma": sigma, "theta": theta, "n": n, "dt": dt,
           "pred_ac1": pred_ac1, "ac1": ac1,
           "mean": mean, "var": var, "pred_var": pred_var,
           "corr_driver": corr_driver,
           "pass": {"unbiased": ok_unbiased, "variance": ok_var,
                    "independent": ok_indep, "coloured": ok_colour,
                    "ac1_matches_declared_dt": ok_matches}}
    out = os.path.join(HERE, "results", "home", "thermal_bath_verify.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rec, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    if verbose:
        print("\nwritten :", out)
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--sigma", type=float, default=0.01)
    ap.add_argument("--theta", type=float, default=1.0)
    ap.add_argument("--dt", type=float, default=1.0)
    a = ap.parse_args()
    if a.verify:
        r = verify(a.n, a.sigma, a.theta, dt=a.dt)
        sys.exit(0 if all(v for v in r["pass"].values() if v is not None) else 2)
    print("import ThermalBath from this module, or run with --verify")
