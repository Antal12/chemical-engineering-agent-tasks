"""Model used by the wrong-method controls (a simple trapezoid method of lines with switchable
physics). mode:
  "pf"       stated model: local fouling rate proportional to the local C_A (the correct law)
  "uniform"  concentration-independent fouling, da/dt = -kd(T) a^d, same everywhere in the bed
  "lumped"   spatially uniform activity driven by the FEED concentration, da/dt = -kd (C0/C_ref) a^d
  "pf_fixed_gas"  stated fouling law, but gas velocity and feed concentration evaluated at 650 K
             for every temperature (the ideal-gas temperature dependence ignored)
"""
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares, minimize

R = 8.314462618
T_REF = 650.0
C_REF = 10.0


class Cond:
    def __init__(self, W, F, P, y):
        self.W, self.F, self.P, self.y = W, F, P, y


def da_c0(T, th, c, mode):
    Tg = T_REF if mode == "pf_fixed_gas" else T
    k = th[0] * math.exp(-th[1] / R * (1 / T - 1 / T_REF))
    return k * c.W * c.P / (c.F * R * Tg), c.y * c.P / (R * Tg)


def kd(T, th):
    return th[2] * math.exp(-th[3] / R * (1 / T - 1 / T_REF))


class Model:
    def __init__(self, mode, n=200):
        self.mode, self.n, self.h = mode, n, 1.0 / n

    def cum(self, a):
        c = np.zeros_like(a)
        c[1:] = np.cumsum(0.5 * self.h * (a[1:] + a[:-1]), axis=0)
        return c

    def mean(self, a):
        return self.h * (a.sum(axis=0) - 0.5 * (a[0] + a[-1]))

    def rhs(self, Tf, th, c):
        def f(t, a):
            T = float(Tf(t))
            ap = np.maximum(a, 0.0)
            Da, C0 = da_c0(T, th, c, self.mode)
            if self.mode == "uniform":
                drive = 1.0
            elif self.mode == "lumped":
                drive = C0 / C_REF
            else:
                drive = C0 * np.exp(-Da * self.cum(ap)) / C_REF
            return -kd(T, th) * drive * ap ** th[4]
        return f

    def X(self, A, T, th, c):
        Da = np.array([da_c0(float(x), th, c, self.mode)[0] for x in np.atleast_1d(T)])
        return 1.0 - np.exp(-Da * self.mean(np.maximum(A, 0.0)))

    def lab(self, T, times, th, c):
        sol = solve_ivp(self.rhs(lambda t: T, th, c), (0, float(np.max(times))), np.ones(self.n + 1),
                        method="DOP853", rtol=1e-9, atol=1e-12, dense_output=True)
        A = sol.sol(np.asarray(times))
        return self.X(A, np.full(len(times), T), th, c)

    def program(self, tp, Tp, th, c):
        a = np.ones(self.n + 1)
        segs = []
        for i in range(len(tp) - 1):
            s = (Tp[i + 1] - Tp[i]) / (tp[i + 1] - tp[i])
            Tf = (lambda t, T0=Tp[i], t0=tp[i], s=s: T0 + s * (np.asarray(t, float) - t0))
            sol = solve_ivp(self.rhs(Tf, th, c), (tp[i], tp[i + 1]), a, method="DOP853",
                            rtol=1e-9, atol=1e-12, dense_output=True)
            segs.append((tp[i], tp[i + 1], Tf, sol.sol))
            a = sol.y[:, -1]
        return segs

    def sampled(self, segs, th, c, K=31):
        out = []
        for t0, t1, Tf, s in segs:
            tt = np.linspace(t0, t1, K)
            out.append(self.X(s(tt), Tf(tt), th, c))
        return np.concatenate(out)

    def at(self, segs, t):
        for t0, t1, Tf, s in segs:
            if t <= t1:
                return s(t), float(Tf(t))
        t0, t1, Tf, s = segs[-1]
        return s(t1), float(Tf(t1))


def load(data_dir):
    data_dir = Path(data_dir)
    runs = {r["run_id"]: r for r in csv.DictReader(open(data_dir / "lab_runs.csv"))}
    obs = {}
    for r in csv.DictReader(open(data_dir / "lab_conversion.csv")):
        obs.setdefault(r["run_id"], []).append((float(r["t_day"]), float(r["X_A"]), float(r["sigma_X"])))
    spec = json.load(open(data_dir / "industrial_bed.json"))
    b, f = spec["bed"], spec["feed"]
    ind = Cond(b["bulk_density_kg_m3"] * math.pi * b["diameter_m"] ** 2 / 4 * b["length_m"],
               f["total_molar_flow_mol_s"], f["pressure_bar"] * 1e5, f["y_A"])
    return runs, obs, spec, ind


def fit(model, runs, obs):
    to_th = lambda p: (math.exp(p[0]) * 1e-4, p[1] * 1e3, math.exp(p[2]) * 1e-3, p[3] * 1e3, p[4])

    def resid(p):
        th = to_th(p)
        out = []
        for rid, rows in obs.items():
            r = runs[rid]
            c = Cond(float(r["W_cat_g"]) / 1e3, float(r["F_total_umol_s"]) / 1e6,
                     float(r["P_bar"]) * 1e5, float(r["y_A_feed"]))
            rows = np.array(rows)
            out.append((rows[:, 1] - model.lab(float(r["T_K"]), rows[:, 0], th, c)) / rows[:, 2])
        return np.concatenate(out)

    best = None
    for p0 in ([0.0, 80.0, 0.0, 130.0, 1.5], [1.0, 100.0, 1.0, 170.0, 2.0]):
        r = least_squares(resid, p0, x_scale=[0.01, 1, 0.01, 1, 0.01], ftol=1e-12, xtol=1e-12,
                          gtol=1e-12, diff_step=1e-7, bounds=([-20, 1, -20, 1, 1.0], [20, 500, 20, 500, 3.0]))
        if best is None or r.cost < best.cost:
            best = r
    return to_th(best.x), 2 * best.cost


def predict(model, th, spec, ind):
    plan = spec["operating_plan"]
    segs = model.program(plan["time_day"], plan["temperature_K"], th, ind)
    X = {}
    for t in spec["prediction_times_day"]:
        A, T = model.at(segs, t)
        X[f"t_{int(round(t))}_day"] = float(model.X(A, T, th, ind)[0])
    A, _ = model.at(segs, plan["time_day"][-1])
    z = np.linspace(0, 1, model.n + 1)
    return X, {"inlet": float(A[0]), "middle": float(np.interp(0.5, z, A)), "outlet": float(A[-1])}


def fresh_T(model, th, ind, Xt, lo=600.0, hi=700.0):
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if 1 - math.exp(-da_c0(mid, th, ind, model.mode)[0]) >= Xt else (mid, hi)
    return hi


def design_npoint(model, th, spec, ind, n=4, margin=1e-4, v0=None):
    """SLSQP optimum of an n-point program in the given model."""
    lim = spec["design_limits"]
    Xt, r = lim["X_target"] + margin, lim["max_ramp_K_per_day"]
    T0 = fresh_T(model, th, ind, Xt)
    unpack = lambda v: ([0.0] + [float(x) for x in v[n:]], [float(x) for x in v[:n]])
    memo = {}

    def xs(v):
        key = tuple(np.round(v, 12))
        if key not in memo:
            tp, Tp = unpack(v)
            memo[key] = (np.full(31 * (n - 1), -1.0) if np.any(np.diff(tp) <= 0.1)
                         else model.sampled(model.program(tp, Tp, th, ind), th, ind))
        return memo[key]

    dt = lambda v, i: v[n + i] - (v[n + i - 1] if i else 0.0)
    cons = [{"type": "ineq", "fun": lambda v: 100 * (xs(v) - Xt)}]
    for i in range(n - 1):
        cons += [{"type": "ineq", "fun": lambda v, i=i: r * dt(v, i) - (v[i + 1] - v[i])},
                 {"type": "ineq", "fun": lambda v, i=i: r * dt(v, i) + (v[i + 1] - v[i])},
                 {"type": "ineq", "fun": lambda v, i=i: dt(v, i) - 1.0}]
    best = None
    starts = [v0] if v0 is not None else []
    for scale in (0.6, 1.0, 1.4):
        t3 = 320.0 * scale
        if n == 4:
            starts.append([T0, T0 + 0.2 * (700 - T0), T0 + 0.45 * (700 - T0), 699.0, 0.35 * t3, 0.65 * t3, t3])
        elif n == 3:
            starts.append([T0, T0 + 0.4 * (700 - T0), 699.0, 0.6 * t3, t3])
        else:
            starts.append([T0, 699.0, 0.9 * t3])
    for s0 in starts:
        res = minimize(lambda v: -v[-1] / 100, s0, method="SLSQP",
                       bounds=[(lim["T_min_K"], lim["T_max_K"])] * n + [(1, lim["max_end_time_day"])] * (n - 1),
                       constraints=cons, options={"maxiter": 300, "ftol": 1e-12})
        if np.all(xs(res.x) >= Xt - 1e-9) and (best is None or res.x[-1] > best.x[-1]):
            best = res
    tp, Tp = unpack(best.x)
    return snap(tp, Tp, lim)


def snap(tp, Tp, lim):
    r = lim["max_ramp_K_per_day"]
    Tp = [min(max(x, lim["T_min_K"]), lim["T_max_K"]) for x in Tp]
    for i in range(len(tp) - 1):
        dT, d = Tp[i + 1] - Tp[i], tp[i + 1] - tp[i]
        if abs(dT) > r * d:
            Tp[i + 1] = Tp[i] + math.copysign(r * d, dT)
        while abs(Tp[i + 1] - Tp[i]) > r * (tp[i + 1] - tp[i]):
            Tp[i + 1] = float(np.nextafter(Tp[i + 1], Tp[i]))
    return [float(x) for x in tp], Tp


def constant_T_run(model, th, ind, T, Xt, t_max=1000.0, margin=1e-4):
    """Longest run at constant T: time at which X falls to Xt + margin."""
    c = Cond(ind.W, ind.F, ind.P, ind.y)
    if 1 - math.exp(-da_c0(T, th, c, model.mode)[0]) < Xt + margin:
        return 0.0
    f = model.rhs(lambda t: T, th, c)

    def ev(t, a):
        return float(model.X(a, T, th, c)[0]) - (Xt + margin)
    ev.terminal, ev.direction = True, -1
    sol = solve_ivp(f, (0, t_max), np.ones(model.n + 1), method="DOP853", rtol=1e-9, atol=1e-12,
                    events=ev)
    return float(sol.t_events[0][0]) if sol.t_events[0].size else t_max


def write(out, consts, X, act, tp, Tp):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    names = ["k_ref_m3_per_kg_s", "E_J_per_mol", "kd_ref_per_day", "Ed_J_per_mol", "d"]
    json.dump({"constants": dict(zip(names, map(float, consts))), "exit_conversion": X,
               "activity_at_300_day": act}, open(out / "predictions.json", "w"), indent=2)
    json.dump({"time_day": list(map(float, tp)), "temperature_K": list(map(float, Tp))},
              open(out / "temperature_program.json", "w"), indent=2)
