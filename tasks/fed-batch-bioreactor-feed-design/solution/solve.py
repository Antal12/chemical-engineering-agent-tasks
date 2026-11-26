"""Reference solution: identify the kinetics, predict the validation run, design the feed.

1. Weighted least squares exactly as stated (all batch rows with their sigma columns, all DO
   samples with sigma_C), Haldane kinetics, from two starting points; the lower minimum is kept.
2. Validation run: segment-by-segment stiff integration (LSODA, rtol 1e-9) with a dense search of
   the dissolved-oxygen minimum.
3. Design: oxygen-limited feeding. Start from "DO tracking" profiles (each segment fed at the
   largest rate that keeps its DO minimum on a slightly raised limit), then polish switch times
   and rates together with SLSQP under the DO, volume and residual-sugar limits (each with a small
   safety margin). The best profile is re-checked at rtol 1e-9 before it is written.
Usage: python solve.py /root/data /root/results
"""
import csv
import json
import math
import os
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, least_squares, minimize, minimize_scalar

DATA = sys.argv[1] if len(sys.argv) > 1 else "/root/data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/root/results"

GIVEN = dict(K_s=0.20, K_m=0.010, K_O=0.10, Y_ps=0.55, m_s=0.022, Y_xo=1.05, m_o=0.023, C_sat=7.00)
NAMES = ["mu_max", "K_i", "Y_xs", "alpha", "beta"]
ATOL = np.array([1e-9, 1e-10, 1e-9, 1e-9, 1e-11])
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f} s]", *a, flush=True)


# ----------------------------------------------------------------------------- model
def rates(S, C, k):
    S = S if S > 0.0 else 0.0
    C = C if C > 0.0 else 0.0
    g = C / (k["K_O"] + C)
    mu = k["mu_max"] * S / (k["K_s"] + S + S * S / k["K_i"]) * g
    sig = S / (k["K_m"] + S) * g
    qp = k["alpha"] * mu + k["beta"] * sig
    qs = mu / k["Y_xs"] + qp / k["Y_ps"] + k["m_s"] * sig
    qo = mu / k["Y_xo"] + k["m_o"] * sig
    return mu, qp, qs, qo


def rhs(t, y, F, kla, SF, k):
    X, S, P, C, V = y
    mu, qp, qs, qo = rates(S, C, k)
    D = F / V
    return [mu * X - D * X, -qs * X + D * (SF - S), qp * X - D * P,
            kla * (k["C_sat"] - C) - 1000.0 * qo * X - D * C, F]


def rhs_held(t, y, Ch, k):
    X, S, P = y
    mu, qp, qs, qo = rates(S, Ch, k)
    return [mu * X, -qs * X, qp * X]


def kset(theta):
    k = dict(GIVEN)
    k.update(zip(NAMES, theta))
    return k


def segment(y, t0, d, F, kla, SF, k, rtol):
    sol = solve_ivp(rhs, (t0, t0 + d), y, args=(F, kla, SF, k), method="LSODA", rtol=rtol,
                    atol=ATOL, dense_output=True)
    if sol.status != 0 or not np.all(np.isfinite(sol.y)):
        raise RuntimeError(sol.message)
    return sol


def seg_cmin(sol, t0, d):
    tg = np.unique(np.concatenate([np.linspace(t0, t0 + d, max(41, int(200 * d) + 1)), sol.t]))
    c = sol.sol(tg)[3]
    j = int(np.argmin(c))
    best = (float(c[j]), float(tg[j]))
    lo, hi = tg[max(j - 1, 0)], tg[min(j + 1, len(tg) - 1)]
    if hi > lo:
        r = minimize_scalar(lambda s: float(sol.sol(s)[3]), bounds=(lo, hi), method="bounded",
                            options={"xatol": 1e-9})
        if r.fun < best[0]:
            best = (float(r.fun), float(r.x))
    return best


def run(y0, segs, kla, SF, k, rtol=1e-9):
    y = np.array(y0, float)
    t0 = 0.0
    cmins = []
    for d, F in segs:
        if d <= 1e-10:
            cmins.append((1e9, t0))
            continue
        sol = segment(y, t0, d, F, kla, SF, k, rtol)
        cmins.append(seg_cmin(sol, t0, d))
        y = sol.y[:, -1].copy()
        t0 += d
    return y, cmins


# ----------------------------------------------------------------------------- data + fit
def load():
    with open(os.path.join(DATA, "batch_conditions.json")) as fh:
        cond = json.load(fh)
    runs = {}
    with open(os.path.join(DATA, "batch_runs.csv")) as fh:
        for row in csv.DictReader(fh):
            r = runs.setdefault(row["run"], {c: [] for c in ("t", "X", "S", "P", "sX", "sS", "sP")})
            for c, col in (("t", "t_h"), ("X", "X_g_per_L"), ("S", "S_g_per_L"), ("P", "P_g_per_L"),
                           ("sX", "sigma_X_g_per_L"), ("sS", "sigma_S_g_per_L"), ("sP", "sigma_P_g_per_L")):
                r[c].append(float(row[col]))
    for name in runs:
        runs[name] = {c: np.array(v) for c, v in runs[name].items()}
        runs[name].update(cond[name])
    with open(os.path.join(DATA, "do_trace_conditions.json")) as fh:
        do = json.load(fh)
    t, c = [], []
    with open(os.path.join(DATA, "do_trace.csv")) as fh:
        for row in csv.DictReader(fh):
            t.append(float(row["t_h"]))
            c.append(float(row["C_mg_per_L"]))
    do["t"], do["C"] = np.array(t), np.array(c)
    return runs, do


def residuals(theta, runs, do):
    k = kset(theta)
    res = []
    for name in sorted(runs):
        r = runs[name]
        sol = solve_ivp(rhs_held, (0.0, r["t"][-1]), [r["X0_g_per_L"], r["S0_g_per_L"], r["P0_g_per_L"]],
                        args=(r["C_held_mg_per_L"], k), method="LSODA", rtol=1e-9, atol=ATOL[:3],
                        dense_output=True)
        Y = sol.sol(r["t"])
        res += [(r["X"] - Y[0]) / r["sX"], (r["S"] - Y[1]) / r["sS"], (r["P"] - Y[2]) / r["sP"]]
    y0 = [do["X0_g_per_L"], do["S0_g_per_L"], do["P0_g_per_L"], do["C0_mg_per_L"], do["V_L"]]
    sol = segment(y0, 0.0, do["t"][-1], 0.0, do["kLa_per_h"], 0.0, k, 1e-9)
    res.append((do["C"] - sol.sol(do["t"])[3]) / do["sigma_C_mg_per_L"])
    return np.concatenate(res)


def identify(runs, do):
    best = None
    for x0 in ([0.4, 20.0, 0.4, 0.2, 0.02], [0.8, 100.0, 0.6, 0.5, 0.06]):
        r = least_squares(residuals, x0, args=(runs, do), bounds=([0.05, 1, 0.05, 0, 0], [3, 1e4, 1, 3, 0.5]),
                          x_scale=np.array(x0), xtol=1e-14, ftol=1e-14, gtol=1e-14)
        log("fit from", x0, "->", np.round(r.x, 6), "J =", round(2 * r.cost, 4))
        if best is None or r.cost < best.cost:
            best = r
    return best.x


# ----------------------------------------------------------------------------- design
class Design:
    def __init__(self, k, spec, rtol=1e-8):
        self.k, self.s, self.rtol = k, spec, rtol
        self.y0 = [spec["X0_g_per_L"], spec["S0_g_per_L"], spec["P0_g_per_L"], spec["C0_mg_per_L"], spec["V0_L"]]
        self.scale = np.array([spec["final_time_h"]] * 6 + [spec["feed_max_L_per_h"]] * 6)
        self.cache = {}

    def segs(self, u):
        z = np.clip(np.asarray(u, float), 0.0, 1.0) * self.scale
        return list(zip(z[:6], z[6:]))

    def ev(self, u):
        key = tuple(np.round(u, 13))
        if key not in self.cache:
            segs = self.segs(u)
            try:
                y, cm = run(self.y0, segs, self.s["kLa_max_per_h"], self.s["S_F_g_per_L"], self.k, self.rtol)
                V = math.fsum([self.s["V0_L"]] + [d * F for d, F in segs])
                self.cache[key] = (y[2] * y[4], np.array([c for c, _ in cm]), V, y[1])
            except RuntimeError:
                self.cache[key] = (0.0, np.full(6, -10.0), 99.0, 99.0)
        return self.cache[key]

    def cons(self, u, m):
        PV, cm, V, S = self.ev(u)
        s = self.s
        return np.concatenate([(cm - s["DO_min_mg_per_L"] * (1 + m)) * 10,
                               [(s["V_max_L"] - 1e-6 - V) * 100, (s["S_final_max_g_per_L"] * (1 - m) - S) * 10]])

    def greedy(self, durs, m):
        """Batch first segment, then each segment at the largest feed with its DO minimum on the limit."""
        s = self.s
        clim = s["DO_min_mg_per_L"] * (1 + m)
        y = np.array(self.y0, float)
        t0, Fs = 0.0, []
        for i, d in enumerate(durs):
            def f(F):
                sol = segment(y, t0, d, F, s["kLa_max_per_h"], s["S_F_g_per_L"], self.k, self.rtol)
                return seg_cmin(sol, t0, d)[0] - clim
            if i == 0:
                F = 0.0
            elif f(s["feed_max_L_per_h"]) >= 0:
                F = s["feed_max_L_per_h"]
            elif f(0.0) < 0:
                F = 0.0
            else:
                F = brentq(f, 0.0, s["feed_max_L_per_h"], xtol=1e-9)
            Vnow = math.fsum([s["V0_L"]] + [a * b for a, b in zip(durs[:i], Fs)])
            F = min(F, max(0.0, (s["V_max_L"] - 1e-6 - Vnow) / d))
            Fs.append(F)
            y = segment(y, t0, d, F, s["kLa_max_per_h"], s["S_F_g_per_L"], self.k, self.rtol).y[:, -1].copy()
            t0 += d
        return np.concatenate([np.array(durs) / s["final_time_h"], np.array(Fs) / s["feed_max_L_per_h"]])

    def polish(self, u0, m, maxiter=150):
        c = [{"type": "ineq", "fun": lambda u: self.cons(u, m)},
             {"type": "eq", "fun": lambda u: np.sum(u[:6]) - 1.0}]
        r = minimize(lambda u: -self.ev(u)[0] / 10.0, u0, method="SLSQP", bounds=[(0.0, 1.0)] * 12,
                     constraints=c, options={"maxiter": maxiter, "ftol": 1e-10, "eps": 1e-5})
        return np.clip(r.x, 0.0, 1.0)


def clean_segments(segs, tf):
    """Drop zero-length segments, merge equal neighbours, make the durations add up to tf exactly."""
    out = []
    for d, F in segs:
        if d < 1e-6:
            continue
        if out and abs(out[-1][1] - F) < 1e-12:
            out[-1] = (out[-1][0] + d, F)
        else:
            out.append((float(d), float(F)))
    total = math.fsum(d for d, _ in out)
    out[-1] = (out[-1][0] + (tf - total), out[-1][1])
    return out


def check(k, spec, segs):
    y0 = [spec["X0_g_per_L"], spec["S0_g_per_L"], spec["P0_g_per_L"], spec["C0_mg_per_L"], spec["V0_L"]]
    y, cm = run(y0, segs, spec["kLa_max_per_h"], spec["S_F_g_per_L"], k, 1e-9)
    V = math.fsum([spec["V0_L"]] + [d * F for d, F in segs])
    ok = (min(c for c, _ in cm) >= spec["DO_min_mg_per_L"] * 1.002 and V <= spec["V_max_L"]
          and y[1] <= spec["S_final_max_g_per_L"] * 0.99)
    return ok, y[2] * y[4], min(c for c, _ in cm), V, y[1]


def design(k, spec, m=0.003):
    D = Design(k, spec)
    tf = spec["final_time_h"]
    best = None
    # batch phase until shortly before the initial sugar runs out, then DO-limited segments
    for rest in ([3, 4, 5, 6, 7], [2, 3, 4, 6, 10], [1, 1, 1, 1, 1]):
        tb = 5.0
        durs = [tb] + list(np.array(rest, float) / sum(rest) * (tf - tb))
        u0 = D.greedy(durs, m)
        u = D.polish(u0, m)
        # SLSQP on a noisy (adaptive-step) objective can end below its start: keep the better one
        for label, uu in (("greedy", u0), ("polished", u)):
            segs = clean_segments(D.segs(uu), tf)
            ok, PV, cmin, V, S = check(k, spec, segs)
            log(f"design start {rest} {label}: P*V = {PV:.4f}, ok = {ok}, DO min = {cmin:.5f}, "
                f"V = {V:.6f}, S = {S:.5f}")
            if ok and (best is None or PV > best[0]):
                best = (PV, segs)
        if time.time() - T0 > 600:
            break
    if best is None:  # fall back to the greedy profile with a larger margin
        segs = clean_segments(D.segs(D.greedy([5.0] + [5.0] * 5, 0.01)), tf)
        best = (check(k, spec, segs)[1], segs)
    return best


def main():
    os.makedirs(OUT, exist_ok=True)
    runs, do = load()
    theta = identify(runs, do)
    k = kset(theta)
    with open(os.path.join(DATA, "validation_run.json")) as fh:
        v = json.load(fh)
    y0 = [v["X0_g_per_L"], v["S0_g_per_L"], v["P0_g_per_L"], v["C0_mg_per_L"], v["V0_L"]]
    segs = [(s["duration_h"], s["feed_L_per_h"]) for s in v["segments"]]
    y, cm = run(y0, segs, v["kLa_per_h"], v["S_F_g_per_L"], k)
    cmin, tmin = min(cm)
    pred = {
        "constants": {"mu_max_per_h": theta[0], "K_i_g_per_L": theta[1], "Y_xs_g_per_g": theta[2],
                      "alpha_g_per_g": theta[3], "beta_g_per_g_h": theta[4]},
        "validation_run": {"X_final_g_per_L": y[0], "S_final_g_per_L": y[1], "P_final_g_per_L": y[2],
                           "V_final_L": math.fsum([v["V0_L"]] + [d * F for d, F in segs]),
                           "DO_min_mg_per_L": cmin, "t_DO_min_h": tmin},
    }
    pred = json.loads(json.dumps(pred, default=float))
    with open(os.path.join(OUT, "predictions.json"), "w") as fh:
        json.dump(pred, fh, indent=2)
    log("predictions", json.dumps(pred["validation_run"]))

    with open(os.path.join(DATA, "design_spec.json")) as fh:
        spec = json.load(fh)
    PV, segs = design(k, spec)
    with open(os.path.join(OUT, "feed_profile.json"), "w") as fh:
        json.dump({"segments": [{"duration_h": float(d), "feed_L_per_h": float(F)} for d, F in segs]}, fh, indent=2)
    log(f"design P*V = {PV:.4f} g with {len(segs)} segments")


if __name__ == "__main__":
    main()
