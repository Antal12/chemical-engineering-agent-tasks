#!/usr/bin/env python3
"""Reference solution: identify the fouling kinetics, predict the industrial bed, design a
temperature-on-stream program.

Usage: python3 solve.py <data_dir> <predictions.json> <temperature_program.json>

Model (as stated in the instruction): isothermal pseudo-steady plug flow of A -> B through a bed
whose activity decays by parallel fouling from A,
    dC/dzeta = -Da(T) a C,   Da = k(T) W P / (F R T),   C(0) = y P / (R T)
    da/dt    = -kd(T) (C / C_ref) a^d
Method of lines in zeta (trapezoid rule on a uniform grid), explicit Runge-Kutta in time.
"""
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares, minimize

R = 8.314462618
T_REF = 650.0
C_REF = 10.0


# --------------------------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------------------------
class Reactor:
    def __init__(self, W, F, P, y):
        self.W, self.F, self.P, self.y = W, F, P, y

    def Da(self, T, th):
        k = th[0] * np.exp(-th[1] / R * (1.0 / T - 1.0 / T_REF))
        return k * self.W * self.P / (self.F * R * T)

    def C0(self, T):
        return self.y * self.P / (R * T)


class Solver:
    def __init__(self, n):
        self.n = n
        self.h = 1.0 / n

    def cumtrapz(self, a):
        out = np.zeros_like(a)
        out[1:] = np.cumsum(0.5 * self.h * (a[1:] + a[:-1]), axis=0)
        return out

    def avg(self, a):
        return self.h * (np.sum(a, axis=0) - 0.5 * (a[0] + a[-1]))

    def rhs(self, Tfun, th, reac):
        def f(t, a):
            T = Tfun(t)
            a = np.maximum(a, 0.0)
            C = reac.C0(T) * np.exp(-reac.Da(T, th) * self.cumtrapz(a))
            kd = th[2] * math.exp(-th[3] / R * (1.0 / T - 1.0 / T_REF))
            return -kd * C / C_REF * a ** th[4]
        return f

    def X(self, A, T, th, reac):
        return 1.0 - np.exp(-reac.Da(T, th) * self.avg(np.maximum(A, 0.0)))

    def constant_T(self, T, times, th, reac):
        times = np.asarray(times, float)
        sol = solve_ivp(self.rhs(lambda t: T, th, reac), (0.0, float(times.max())),
                        np.ones(self.n + 1), method="DOP853", rtol=1e-10, atol=1e-13,
                        dense_output=True)
        return self.X(sol.sol(times), T, th, reac)

    def program(self, tp, Tp, th, reac, rtol=1e-10):
        """List of (t0, t1, T(t), dense solution) for a piecewise-linear program."""
        a = np.ones(self.n + 1)
        segs = []
        for i in range(len(tp) - 1):
            t0, t1 = tp[i], tp[i + 1]
            s = (Tp[i + 1] - Tp[i]) / (t1 - t0)
            Tf = (lambda t, T0=Tp[i], t0=t0, s=s: T0 + s * (np.asarray(t, float) - t0))
            sol = solve_ivp(self.rhs(lambda t, Tf=Tf: float(Tf(t)), th, reac), (t0, t1), a,
                            method="DOP853", rtol=rtol, atol=rtol * 1e-3, dense_output=True)
            segs.append((t0, t1, Tf, sol.sol))
            a = sol.y[:, -1]
        return segs

    def sampled_X(self, segs, th, reac, K):
        out = []
        for t0, t1, Tf, s in segs:
            tt = np.linspace(t0, t1, K)
            out.append(self.X(s(tt), Tf(tt), th, reac))
        return np.concatenate(out)

    def min_X(self, segs, th, reac, spacing=0.02):
        m = math.inf
        for t0, t1, Tf, s in segs:
            tt = np.linspace(t0, t1, max(500, int((t1 - t0) / spacing) + 1))
            m = min(m, float(self.X(s(tt), Tf(tt), th, reac).min()))
        return m


# --------------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------------
def load(data_dir):
    runs = {}
    with open(data_dir / "lab_runs.csv") as fh:
        for r in csv.DictReader(fh):
            runs[r["run_id"]] = (float(r["T_K"]),
                                 Reactor(float(r["W_cat_g"]) * 1e-3, float(r["F_total_umol_s"]) * 1e-6,
                                         float(r["P_bar"]) * 1e5, float(r["y_A_feed"])))
    obs = {}
    with open(data_dir / "lab_conversion.csv") as fh:
        for r in csv.DictReader(fh):
            obs.setdefault(r["run_id"], []).append((float(r["t_day"]), float(r["X_A"]),
                                                    float(r["sigma_X"])))
    spec = json.loads((data_dir / "industrial_bed.json").read_text())
    b, f = spec["bed"], spec["feed"]
    W = b["bulk_density_kg_m3"] * math.pi * b["diameter_m"] ** 2 / 4.0 * b["length_m"]
    ind = Reactor(W, f["total_molar_flow_mol_s"], f["pressure_bar"] * 1e5, f["y_A"])
    return runs, obs, spec, ind


def to_theta(p):
    return (math.exp(p[0]) * 1e-4, p[1] * 1e3, math.exp(p[2]) * 1e-3, p[3] * 1e3, p[4])


# --------------------------------------------------------------------------------------------
# main steps
# --------------------------------------------------------------------------------------------
def identify(runs, obs, solver):
    def resid(p):
        th = to_theta(p)
        out = []
        for rid, rows in obs.items():
            T, reac = runs[rid]
            rows = np.array(rows)
            out.append((rows[:, 1] - solver.constant_T(T, rows[:, 0], th, reac)) / rows[:, 2])
        return np.concatenate(out)

    best = None
    for p0 in ([0.0, 80.0, 0.0, 130.0, 1.5], [1.0, 100.0, 1.0, 170.0, 2.0]):
        r = least_squares(resid, p0, x_scale=[0.01, 1, 0.01, 1, 0.01], ftol=1e-14, xtol=1e-14,
                          gtol=1e-14, diff_step=1e-7,
                          bounds=([-20, 1, -20, 1, 1.0], [20, 500, 20, 500, 3.0]))
        print("  fit from", p0, "-> S = %.4f" % (2 * r.cost), to_theta(r.x), flush=True)
        if best is None or r.cost < best.cost:
            best = r
    return to_theta(best.x)


def predict(th, spec, ind, solver):
    plan = spec["operating_plan"]
    segs = solver.program(plan["time_day"], plan["temperature_K"], th, ind)

    def at(t):
        for t0, t1, Tf, s in segs:
            if t <= t1:
                return s(t), float(Tf(t))
        return segs[-1][3](segs[-1][1]), float(segs[-1][2](segs[-1][1]))

    X = {}
    for t in spec["prediction_times_day"]:
        A, T = at(t)
        X[f"t_{int(round(t))}_day"] = float(solver.X(A, T, th, ind))
    A_end, _ = at(plan["time_day"][-1])
    zeta = np.linspace(0, 1, solver.n + 1)
    act = {"inlet": float(A_end[0]), "middle": float(np.interp(0.5, zeta, A_end)),
           "outlet": float(A_end[-1])}
    return X, act


def design(th, spec, ind, coarse, fine, margin=1e-4):
    """4-point program of maximum length. SLSQP on (T0..T3, t1..t3) with the conversion required
    at 31 equally spaced instants of every segment (coarse grid, with a small conversion margin
    that covers the coarse-grid error), from three starts; the best design is then confirmed by
    a dense check on the fine grid, re-optimising with a larger margin if it ever dips."""
    lim = spec["design_limits"]
    Xt, r = lim["X_target"], lim["max_ramp_K_per_day"]
    Tlo, Thi = lim["T_min_K"], lim["T_max_K"]
    K = 31
    lo, hi = Tlo, Thi           # lowest start temperature that meets the target when fresh
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if 1 - math.exp(-ind.Da(mid, th)) >= Xt + margin else (mid, hi)
    T_start = hi
    unpack = lambda v: ([0.0, float(v[4]), float(v[5]), float(v[6])], [float(x) for x in v[:4]])
    bounds = [(Tlo, Thi)] * 4 + [(1.0, lim["max_end_time_day"])] * 3

    def solve(v0, m):
        memo = {}

        def xs(v):
            key = tuple(np.round(v, 12))
            if key not in memo:
                tp, Tp = unpack(v)
                if np.any(np.diff(tp) <= 0.1):
                    memo[key] = np.full(3 * K, -1.0)
                else:
                    memo[key] = coarse.sampled_X(coarse.program(tp, Tp, th, ind, rtol=1e-9),
                                                 th, ind, K)
            return memo[key]

        dt = lambda v, i: v[4 + i] - (v[3 + i] if i else 0.0)
        cons = [{"type": "ineq", "fun": lambda v: 100.0 * (xs(v) - Xt - m)}]
        for i in range(3):
            cons += [{"type": "ineq", "fun": lambda v, i=i: r * dt(v, i) - (v[i + 1] - v[i])},
                     {"type": "ineq", "fun": lambda v, i=i: r * dt(v, i) + (v[i + 1] - v[i])},
                     {"type": "ineq", "fun": lambda v, i=i: dt(v, i) - 1.0}]
        res = minimize(lambda v: -v[6] / 100.0, v0, method="SLSQP", bounds=bounds,
                       constraints=cons, options={"maxiter": 300, "ftol": 1e-12})
        return res

    def snapped(v):
        tp, Tp = unpack(v)
        Tp = [min(max(x, Tlo), Thi) for x in Tp]
        for i in range(3):          # every ramp exactly within the limit (floating-point safe)
            dT, dtt = Tp[i + 1] - Tp[i], tp[i + 1] - tp[i]
            if abs(dT) > r * dtt:
                Tp[i + 1] = Tp[i] + math.copysign(r * dtt, dT)
            while abs(Tp[i + 1] - Tp[i]) > r * (tp[i + 1] - tp[i]):
                Tp[i + 1] = float(np.nextafter(Tp[i + 1], Tp[i]))
        return tp, Tp

    best = None
    for f1, f2, t3 in [(0.35, 0.65, 320.0), (0.25, 0.6, 300.0), (0.45, 0.75, 330.0)]:
        v0 = [T_start, T_start + 0.25 * (Thi - T_start), T_start + 0.55 * (Thi - T_start), Thi - 1,
              f1 * t3, f2 * t3, t3]
        res = solve(v0, margin)
        print("  SLSQP start t3=%.0f -> t_end %.3f (%s)" % (t3, res.x[6], res.message), flush=True)
        if res.success and (best is None or res.x[6] > best.x[6]):
            best = res
    v = best.x
    for m in (margin, 2 * margin, 5 * margin, 10 * margin):
        if m != margin:
            v = solve(v, m).x
        tp, Tp = snapped(v)
        x_min = fine.min_X(fine.program(tp, Tp, th, ind), th, ind)
        print("  margin %.1e: t_end %.3f, dense minimum X %.6f" % (m, tp[-1], x_min), flush=True)
        if x_min >= Xt + 0.25 * margin:
            return tp, Tp
    raise RuntimeError("no feasible program found")


def main():
    t0 = time.time()
    data_dir = Path(sys.argv[1])
    pred_path, prog_path = Path(sys.argv[2]), Path(sys.argv[3])
    runs, obs, spec, ind = load(data_dir)
    fine, coarse = Solver(800), Solver(100)

    print("identifying constants ...", flush=True)
    th = identify(runs, obs, Solver(400))
    print("predicting ...", flush=True)
    X, act = predict(th, spec, ind, fine)
    print("  ", X, act, flush=True)
    print("designing the temperature program ...", flush=True)
    tp, Tp = design(th, spec, ind, coarse, fine)
    print("  program", tp, Tp, flush=True)

    pred = {"constants": {"k_ref_m3_per_kg_s": th[0], "E_J_per_mol": th[1], "kd_ref_per_day": th[2],
                          "Ed_J_per_mol": th[3], "d": th[4]},
            "exit_conversion": X, "activity_at_300_day": act}
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    pred_path.write_text(json.dumps(pred, indent=2) + "\n")
    prog_path.write_text(json.dumps({"time_day": tp, "temperature_K": Tp}, indent=2) + "\n")
    print("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
