#!/usr/bin/env python3
"""Reference solution: identify the column constants, predict a constant-reflux batch and design a
minimum-time piecewise-constant reflux policy.

Usage: solve.py <predictions.json> <reflux_policy.json> [data_dir]

Steps
1. Identification: weighted least squares over the stated residuals (bubble T, vapour y, pilot
   xD), solved with a trust-region least-squares method from two starts.
2. Prediction: quasi-steady stage-to-stage column + Rayleigh still balance, integrated in the
   amount of distillate collected with a tight-tolerance Runge-Kutta method.
3. Design: purity and recovery are both active at the minimum batch time, which fixes the total
   distillate and the final still composition. The four reflux ratios and three switch points
   are searched with SLSQP on a spline surrogate of xD(xS, R) (fixed-step RK4, so the search
   sees a smooth function) from several starts; the last reflux ratio is then re-solved on the
   exact model so that the targets (spec + 2e-6) are met exactly.
"""
import csv
import json
import math
import os
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import brentq, least_squares, minimize

P_KPA = 101.325
ANT_A = (6.0912, 1203.4, 222.6)
ANT_B = (6.1764, 1342.5, 217.8)
N_TRAYS = 8
LN10 = math.log(10.0)
SIG_T, SIG_Y, SIG_XD = 0.15, 0.006, 0.004
PILOT = dict(S0=25.0, x0=0.40, V=10.0, R=2.0)
PRED = dict(S0=80.0, x0=0.35, V=30.0, R=3.5, D_at=(0.0, 6.0, 12.0, 18.0, 24.0), D_end=24.0,
            level=0.90)
DES = dict(S0=100.0, x0=0.45, V=40.0, R_min=1.0, R_max=30.0, n_seg=4, min_dur=0.25,
           S_min=20.0, purity=0.95, recovery=0.92)
MARGIN = 2e-6          # safety margin on purity and recovery for the exact-model design


# ----------------------------------------------------------------------------- thermodynamics
def _tb(ant):
    a, b, c = ant
    return b / (a - math.log10(P_KPA)) - c


TB_A, TB_B = _tb(ANT_A), _tb(ANT_B)


def bubble(x, a12, a21):
    """Bubble temperature (degC) and vapour mole fraction of A, van Laar liquid, ideal vapour."""
    x = min(1.0, max(0.0, x))
    xb = 1.0 - x
    if x == 0.0:
        lga, lgb = a12, 0.0
    elif xb == 0.0:
        lga, lgb = 0.0, a21
    else:
        d = a12 * x + a21 * xb
        lga = a12 * (a21 * xb / d) ** 2 if d > 0 else 0.0
        lgb = a21 * (a12 * x / d) ** 2 if d > 0 else 0.0
    ka, kb = x * math.exp(lga), xb * math.exp(lgb)
    T = x * TB_A + xb * TB_B
    for _ in range(100):
        sa = ka * 10.0 ** (ANT_A[0] - ANT_A[1] / (T + ANT_A[2]))
        sb = kb * 10.0 ** (ANT_B[0] - ANT_B[1] / (T + ANT_B[2]))
        s = sa + sb
        ds = sa * LN10 * ANT_A[1] / (T + ANT_A[2]) ** 2 + sb * LN10 * ANT_B[1] / (T + ANT_B[2]) ** 2
        step = (math.log(s) - math.log(P_KPA)) * s / ds
        T -= step
        if abs(step) < 1e-11:
            break
    sa = ka * 10.0 ** (ANT_A[0] - ANT_A[1] / (T + ANT_A[2]))
    sb = kb * 10.0 ** (ANT_B[0] - ANT_B[1] / (T + ANT_B[2]))
    return T, sa / (sa + sb)


def y_eq(x, th):
    """Equilibrium vapour mole fraction of A over liquid x (th = (A12, A21, E))."""
    return bubble(x, th[0], th[1])[1]


# ----------------------------------------------------------------------------- column
def _mismatch(xd, xs, R, th):
    E = th[2]
    y = y_eq(xs, th)
    for _ in range(N_TRAYS):
        x = min(1.0, max(0.0, ((R + 1.0) * y - xd) / R))
        y = y + E * (y_eq(x, th) - y)
    return y - xd


def xd_exact(xs, R, th):
    lo = y_eq(xs, th)
    if _mismatch(1.0, xs, R, th) >= 0.0:
        return 1.0
    if _mismatch(lo, xs, R, th) <= 0.0:
        return lo
    return brentq(_mismatch, lo, 1.0, args=(xs, R, th), xtol=1e-14, rtol=1e-15, maxiter=300)


def simulate(S0, x0, V, segs, xd_fn, rtol=1e-10):
    """segs: list of (R, dD). Integrates dxS/dDc = -(xD - xS)/(S0 - Dc) segment by segment."""
    D, xs, t, recs = 0.0, x0, 0.0, []
    for R, dD in segs:
        if D + dD >= S0:
            return None

        def rhs(Dc, z, R=R):
            return [-(xd_fn(z[0], R) - z[0]) / (S0 - Dc)]

        sol = solve_ivp(rhs, (D, D + dD), [xs], method="DOP853", rtol=rtol, atol=1e-13,
                        dense_output=True)
        recs.append((R, D, D + dD, sol.sol))
        xs = float(sol.y[0, -1])
        D += dD
        t += (R + 1.0) * dD / V
    nA = S0 * x0 - (S0 - D) * xs
    return dict(D=D, xs=xs, t=t, avg=nA / D, rec=nA / (S0 * x0), recs=recs)


# ----------------------------------------------------------------------------- data and fit
def load(data_dir):
    with open(os.path.join(data_dir, "vle_txy.csv")) as fh:
        rows = list(csv.DictReader(fh))
    vle = np.array([[float(r["x_A"]), float(r["T_degC"]), float(r["y_A"])] for r in rows])
    with open(os.path.join(data_dir, "pilot_run.csv")) as fh:
        rows = list(csv.DictReader(fh))
    pil = np.array([[float(r["distillate_collected_kmol"]), float(r["xD_A"])] for r in rows])
    return vle, pil


def residuals(th, vle, pil):
    th = tuple(th)
    r = []
    for x, T, y in vle:
        Tm, ym = bubble(x, th[0], th[1])
        r += [(Tm - T) / SIG_T, (ym - y) / SIG_Y]
    S0, x0, V, R = PILOT["S0"], PILOT["x0"], PILOT["V"], PILOT["R"]
    sim = simulate(S0, x0, V, [(R, float(pil[:, 0].max()))], lambda xs, R: xd_exact(xs, R, th))
    (_, _, _, f), = sim["recs"]
    for d, xd in pil:
        r.append((xd_exact(float(f(d)[0]), R, th) - xd) / SIG_XD)
    return np.array(r)


def fit(vle, pil):
    best = None
    for start in ((0.2, 0.5, 0.8), (1.0, 1.0, 0.4)):
        res = least_squares(residuals, start, args=(vle, pil), bounds=([0, 0, 0.05], [3, 3, 1]),
                            x_scale=[0.1, 0.1, 0.1], xtol=1e-14, ftol=1e-14, gtol=1e-14,
                            diff_step=1e-6)
        print(f"  start {start}: theta = {res.x}, J = {2 * res.cost:.6f}", flush=True)
        if best is None or res.cost < best.cost:
            best = res
    return tuple(float(v) for v in best.x)


# ----------------------------------------------------------------------------- prediction
def predict(th):
    p = PRED
    xd_fn = lambda xs, R: xd_exact(xs, R, th)
    sim = simulate(p["S0"], p["x0"], p["V"], [(p["R"], p["D_end"])], xd_fn)
    (_, d0, d1, f), = sim["recs"]
    xd_at = [xd_exact(float(f(d)[0]), p["R"], th) for d in p["D_at"]]
    g = lambda d: xd_exact(float(f(d)[0]), p["R"], th) - p["level"]
    d_cross = brentq(g, d0, d1, xtol=1e-12, rtol=1e-15)
    out = {"A12": th[0], "A21": th[1], "E_MV": th[2]}
    for d, v in zip(p["D_at"], xd_at):
        out[f"xD_at_Dc_{int(d)}"] = v
    out["xS_end"] = sim["xs"]
    out["xD_average"] = sim["avg"]
    out["t_xD_090_h"] = d_cross * (p["R"] + 1.0) / p["V"]
    return out


# ----------------------------------------------------------------------------- design
def surrogate(th):
    """Bicubic spline of xD over (xS, ln R); used only to search, never to certify."""
    xs_grid = np.r_[np.linspace(0.01, 0.10, 46)[:-1], np.linspace(0.10, 0.50, 121)]
    lr_grid = np.linspace(math.log(DES["R_min"]), math.log(DES["R_max"]), 60)
    Z = np.array([[xd_exact(xs, math.exp(lr), th) for lr in lr_grid] for xs in xs_grid])
    spl = RectBivariateSpline(xs_grid, lr_grid, Z, kx=3, ky=3)
    return lambda xs, R: float(spl(xs, math.log(R))[0, 0])


def end_targets():
    """Purity and recovery both active: the total distillate and final still state are fixed."""
    d = DES
    p, r = d["purity"] + MARGIN, d["recovery"] + MARGIN
    n_a = r * d["S0"] * d["x0"]
    D_tot = n_a / p
    xs_f = (d["S0"] * d["x0"] - n_a) / (d["S0"] - D_tot)
    return D_tot, xs_f


def xs_end_rk4(Rs, bounds, xd_fn, steps=80):
    """Still composition at the end of the cut, fixed-step RK4 in Dc (smooth in the inputs)."""
    S0, xs = DES["S0"], DES["x0"]
    for R, (a, b) in zip(Rs, zip(bounds[:-1], bounds[1:])):
        h = (b - a) / steps
        f = lambda D, x: -(xd_fn(x, R) - x) / (S0 - D)
        D = a
        for _ in range(steps):
            k1 = f(D, xs)
            k2 = f(D + h / 2, xs + h / 2 * k1)
            k3 = f(D + h / 2, xs + h / 2 * k2)
            k4 = f(D + h, xs + h * k3)
            xs += h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            D += h
    return xs


def search(xd_fn, u0, D_tot, xs_f):
    """u = (R_1..R_K, Dc at the K-1 switches): minimise sum (R_k+1) dD_k / V subject to the
    still reaching xs_f by D_tot, segment durations >= min_dur and ordered switches."""
    d, K = DES, DES["n_seg"]

    def split(u):
        Rs = u[:K]
        bnd = np.r_[0.0, u[K:], D_tot]
        return Rs, bnd

    def obj(u):
        Rs, bnd = split(u)
        return float(np.sum((Rs + 1.0) * np.diff(bnd)) / d["V"])

    def con(u):
        Rs, bnd = split(u)
        dur = (Rs + 1.0) * np.diff(bnd) / d["V"]
        return np.r_[(xs_f - xs_end_rk4(Rs, bnd, xd_fn)) * 1e3, dur - d["min_dur"] - 1e-6]

    bounds = [(d["R_min"], d["R_max"])] * K + [(0.1, D_tot - 0.1)] * (K - 1)
    res = minimize(obj, u0, method="SLSQP", bounds=bounds,
                   constraints=[{"type": "ineq", "fun": con}],
                   options=dict(maxiter=500, ftol=1e-13, eps=1e-7))
    return res.x, obj(res.x), bool(np.all(con(res.x) >= -1e-7))


def exact_repair(u, th, D_tot, xs_f):
    """Keep R_1..R_{K-1} and the switches; set R_K so the exact model just meets the targets."""
    d, K = DES, DES["n_seg"]
    bnd = np.r_[0.0, u[K:], D_tot]
    xd_fn = lambda xs, R: xd_exact(xs, R, th)

    def gap(RK):
        segs = [(R, dD) for R, dD in zip(np.r_[u[:K - 1], RK], np.diff(bnd))]
        return simulate(d["S0"], d["x0"], d["V"], segs, xd_fn)["xs"] - xs_f

    lo, hi = max(d["R_min"], u[K - 1] - 1.0), min(d["R_max"], u[K - 1] + 1.0)
    RK = brentq(gap, lo, hi, xtol=1e-12)
    return np.r_[u[:K - 1], RK + 1e-9, u[K:]]


def design(th):
    d, K = DES, DES["n_seg"]
    D_tot, xs_f = end_targets()
    print(f"  targets: D_tot = {D_tot:.6f} kmol, final xS = {xs_f:.6f}", flush=True)
    print("  building xD(xS, R) surrogate", flush=True)
    sur = surrogate(th)
    best = None
    for lo, hi in ((2.0, 12.0), (3.0, 8.0), (4.0, 6.0), (1.5, 20.0)):
        for w in ((0.25, 0.25, 0.25), (0.5, 0.25, 0.15)):
            u0 = np.r_[np.geomspace(lo, hi, K), D_tot * np.cumsum(w)]
            u, T, ok = search(sur, u0, D_tot, xs_f)
            print(f"  start R {lo}-{hi}, splits {w}: t = {T:.6f} h feasible={ok}", flush=True)
            if ok and (best is None or T < best[1]):
                best = (u, T)
    u = exact_repair(best[0], th, D_tot, xs_f)
    bnd = np.r_[0.0, u[K:], D_tot]
    segs = list(zip(u[:K], np.diff(bnd)))
    sim = simulate(d["S0"], d["x0"], d["V"], segs, lambda xs, R: xd_exact(xs, R, th))
    print(f"  exact check: purity {sim['avg']:.8f} recovery {sim['rec']:.8f} "
          f"still {d['S0'] - sim['D']:.3f} kmol time {sim['t']:.6f} h", flush=True)
    assert sim["avg"] >= d["purity"] and sim["rec"] >= d["recovery"]
    t, out = 0.0, []
    for R, dD in segs:
        t += (R + 1.0) * dD / d["V"]
        out.append({"reflux_ratio": float(R), "end_time_h": float(t)})
    return {"segments": out}


def main():
    out_pred, out_design = sys.argv[1], sys.argv[2]
    data_dir = sys.argv[3] if len(sys.argv) > 3 else "/root/data"
    vle, pil = load(data_dir)
    print("identification", flush=True)
    th = fit(vle, pil)
    print("prediction", flush=True)
    pred = predict(th)
    print("design", flush=True)
    pol = design(th)
    for path, obj in ((out_pred, pred), (out_design, pol)):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as fh:
            json.dump(obj, fh, indent=2)
    print(json.dumps(pred, indent=2))
    print(json.dumps(pol, indent=2))


if __name__ == "__main__":
    main()
