#!/usr/bin/env python3
"""Independent correct method (written separately from solution/solve.py and tests/plant.py).

Differences from the reference solution:
  * axial model: finite volumes with the exact exponential decay of C across each cell
    (C_out = C_in exp(-Da a_cell / N)), cell-centred activity, 1000 cells;
  * time integration: LSODA instead of DOP853;
  * fit: Levenberg-Marquardt ("lm") in log-parameters with d = 1 + exp(q), different starts;
  * design: touching-chord shooting searched by Nelder-Mead: T0 is the lowest fresh start
    temperature (plus margin); for break times t1, t2 the temperatures T1, T2 are found by root
    finding so that the segment's minimum conversion just meets the target plus margin; the last
    segment leaves (t2, T2) with slope s3 and the run ends when X reaches the target (event) or T
    reaches T_max. Free variables (t1, t2, s3). Then a dense check on the fine grid.

Usage: python independent_method.py <data_dir> <out_dir>
"""
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, least_squares, minimize

RG = 8.314462618
TR = 650.0
CR = 10.0


class FV:
    """Finite-volume bed: n cells, activity at cell centres."""

    def __init__(self, n):
        self.n = n

    def inlet_conc(self, a, Da, C0):
        # concentration entering each cell and the cell-centre value (half-cell decay)
        steps = Da * a / self.n
        c_in = C0 * np.exp(-np.concatenate([[0.0], np.cumsum(steps)[:-1]]))
        return c_in, c_in * np.exp(-0.5 * steps)

    def conversion(self, a, Da):
        return 1.0 - np.exp(-Da * np.mean(np.clip(a, 0, None), axis=0))


def da_c0(T, th, cond):
    W, F, P, y = cond
    k = math.exp(th[0]) * math.exp(-th[1] * 1e3 / RG * (1 / T - 1 / TR))
    return k * W * P / (F * RG * T), y * P / (RG * T)


def kd(T, th):
    return math.exp(th[2]) * math.exp(-th[3] * 1e3 / RG * (1 / T - 1 / TR))


def make_rhs(fv, Tfun, th, cond):
    def rhs(t, a):
        T = Tfun(t)
        Da, C0 = da_c0(T, th, cond)
        ap = np.clip(a, 0, None)
        _, cc = fv.inlet_conc(ap, Da, C0)
        return -kd(T, th) * cc / CR * ap ** th[4]
    return rhs


def lab_model(fv, T, times, th, cond):
    sol = solve_ivp(make_rhs(fv, lambda t: T, th, cond), (0, max(times)), np.ones(fv.n),
                    method="LSODA", rtol=1e-10, atol=1e-12, t_eval=np.sort(times))
    if not sol.success or sol.y.shape[1] != len(times) or not np.all(np.isfinite(sol.y)):
        return np.zeros(len(times))      # unphysical trial step: large residuals
    Da, _ = da_c0(T, th, cond)
    X = np.array([fv.conversion(sol.y[:, i], Da) for i in range(sol.y.shape[1])])
    out = np.empty(len(times))
    out[np.argsort(times)] = X
    return out


def simulate(fv, pts, th, cond, rtol=1e-10, events=None):
    """Piecewise-linear program; returns segment list (t0, t1, Tf, dense sol)."""
    a = np.ones(fv.n)
    segs = []
    for (t0, T0), (t1, T1) in zip(pts[:-1], pts[1:]):
        s = (T1 - T0) / (t1 - t0)
        Tf = (lambda t, T0=T0, t0=t0, s=s: T0 + s * (t - t0))
        sol = solve_ivp(make_rhs(fv, Tf, th, cond), (t0, t1), a, method="LSODA", rtol=rtol,
                        atol=rtol * 1e-3, dense_output=True)
        segs.append((t0, t1, Tf, sol.sol))
        a = sol.y[:, -1]
    return segs, a


def X_at(fv, segs, t, th, cond):
    for t0, t1, Tf, s in segs:
        if t <= t1 + 1e-12:
            return fv.conversion(s(min(t, t1)), da_c0(Tf(min(t, t1)), th, cond)[0])
    t0, t1, Tf, s = segs[-1]
    return fv.conversion(s(t1), da_c0(Tf(t1), th, cond)[0])


def dense_min(fv, segs, th, cond, spacing=0.02, min_points=400):
    m = 1.0
    for t0, t1, Tf, s in segs:
        tt = np.linspace(t0, t1, max(min_points, int((t1 - t0) / spacing) + 1))
        Da = np.array([da_c0(Tf(t), th, cond)[0] for t in tt])
        m = min(m, float(fv.conversion(s(tt), Da).min()))
    return m


def main():
    t_start = time.time()
    data, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    runs = {r["run_id"]: r for r in csv.DictReader(open(data / "lab_runs.csv"))}
    rows = list(csv.DictReader(open(data / "lab_conversion.csv")))
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(r["run_id"], []).append(i)
    spec = json.load(open(data / "industrial_bed.json"))

    fv_lab = FV(600)

    # optimiser variables q = (ln k_ref, E [kJ/mol], ln kd_ref, Ed [kJ/mol], ln(d - 1)) keep d > 1
    unq = lambda q: np.array([q[0], q[1], q[2], q[3], 1.0 + math.exp(q[4])])

    def resid(q):
        th = unq(q)
        res = np.empty(len(rows))
        for rid, idx in groups.items():
            r = runs[rid]
            cond = (float(r["W_cat_g"]) / 1e3, float(r["F_total_umol_s"]) / 1e6,
                    float(r["P_bar"]) * 1e5, float(r["y_A_feed"]))
            t = np.array([float(rows[i]["t_day"]) for i in idx])
            Xm = lab_model(fv_lab, float(r["T_K"]), t, th, cond)
            for j, i in enumerate(idx):
                res[i] = (float(rows[i]["X_A"]) - Xm[j]) / float(rows[i]["sigma_X"])
        return res

    best = None
    for p0 in ([math.log(5e-4), 60.0, math.log(1e-2), 100.0, math.log(0.1)],
               [math.log(3e-4), 110.0, math.log(3e-3), 170.0, math.log(1.0)]):
        r = least_squares(resid, p0, method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15,
                          x_scale=[0.01, 1.0, 0.01, 1.0, 0.01], diff_step=1e-7, max_nfev=3000)
        print("fit", p0, "->", r.x, 2 * r.cost, flush=True)
        if best is None or r.cost < best.cost:
            best = r
    th = unq(best.x)
    assert 1.0 <= th[4] <= 3.0
    consts = {"k_ref_m3_per_kg_s": math.exp(th[0]), "E_J_per_mol": th[1] * 1e3,
              "kd_ref_per_day": math.exp(th[2]), "Ed_J_per_mol": th[3] * 1e3, "d": th[4]}
    print(consts, flush=True)

    b, f = spec["bed"], spec["feed"]
    W = b["bulk_density_kg_m3"] * b["length_m"] * math.pi * b["diameter_m"] ** 2 / 4
    cond = (W, f["total_molar_flow_mol_s"], f["pressure_bar"] * 1e5, f["y_A"])

    fine = FV(1000)
    plan = spec["operating_plan"]
    segs, a_end = simulate(fine, list(zip(plan["time_day"], plan["temperature_K"])), th, cond)
    X = {f"t_{int(round(t))}_day": float(X_at(fine, segs, t, th, cond)) for t in spec["prediction_times_day"]}
    # cell-centred activity -> values at z = 0, L/2, L by quadratic extrapolation / interpolation
    zc = (np.arange(fine.n) + 0.5) / fine.n
    ext = lambda z, i: float(np.polyval(np.polyfit(zc[i], a_end[i], 2), z))
    act = {"inlet": ext(0.0, slice(0, 3)), "middle": float(0.5 * (a_end[fine.n // 2 - 1] + a_end[fine.n // 2])),
           "outlet": ext(1.0, slice(fine.n - 3, fine.n))}
    print(X, act, flush=True)
    json.dump({"constants": consts, "exit_conversion": X, "activity_at_300_day": act},
              open(out / "predictions.json", "w"), indent=2)

    # ---- design by touching-chord shooting ----
    # For given break times t1, t2 the temperatures T1, T2 are the lowest that keep the minimum
    # conversion over their segment at X_target + margin (root finding); the last segment then
    # leaves (t2, T2) with slope s3 and ends when X falls to the target or T reaches T_max.
    lim = spec["design_limits"]
    Xt, rmax, Tmin, Tmax = lim["X_target"], lim["max_ramp_K_per_day"], lim["T_min_K"], lim["T_max_K"]
    margin = 2e-4
    lo, hi = Tmin, Tmax
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if 1 - math.exp(-da_c0(mid, th, cond)[0]) >= Xt + margin:
            hi = mid
        else:
            lo = mid
    T0 = hi
    coarse = FV(120)

    def seg(fv, a0, t0, Ta, t1, Tb, rtol=1e-8):
        s = (Tb - Ta) / (t1 - t0)
        Tf = lambda t: Ta + s * (t - t0)
        sol = solve_ivp(make_rhs(fv, Tf, th, cond), (t0, t1), a0, method="LSODA", rtol=rtol,
                        atol=rtol * 1e-3, dense_output=True)
        return (t0, t1, Tf, sol.sol), sol.y[:, -1]

    def touch(fv, a0, t0, Ta, t1, m, spacing=1.0):
        f = lambda Tb: dense_min(fv, [seg(fv, a0, t0, Ta, t1, Tb)[0]], th, cond, spacing, 60) - (Xt + m)
        lo_, hi_ = max(Tmin, Ta - rmax * (t1 - t0)), min(Tmax, Ta + rmax * (t1 - t0))
        if f(hi_) < 0:
            return None
        if f(lo_) >= 0:
            return lo_
        return brentq(f, lo_, hi_, xtol=1e-7)

    def shoot(x, fv, m, spacing=1.0):
        t1, t2, s3 = x
        if not (5.0 < t1 < t2 - 5.0) or not (0.0 <= s3 <= rmax):
            return None, 0.0
        T1 = touch(fv, np.ones(fv.n), 0.0, T0, t1, m, spacing)
        if T1 is None:
            return None, 0.0
        _, a1 = seg(fv, np.ones(fv.n), 0.0, T0, t1, T1)
        T2 = touch(fv, a1, t1, T1, t2, m, spacing)
        if T2 is None:
            return None, 0.0
        _, a2 = seg(fv, a1, t1, T1, t2, T2)
        t_lim = min(t2 + (Tmax - T2) / s3 if s3 > 0 else 1e9, lim["max_end_time_day"])
        Tf = lambda t: T2 + s3 * (t - t2)

        def ev(t, y):
            return fv.conversion(y, da_c0(Tf(t), th, cond)[0]) - (Xt + m)
        ev.terminal, ev.direction = True, -1
        sol = solve_ivp(make_rhs(fv, Tf, th, cond), (t2, t_lim), a2, method="LSODA", rtol=1e-9,
                        atol=1e-12, events=ev)
        t3 = float(sol.t_events[0][0]) if sol.t_events[0].size else t_lim
        return [(0.0, T0), (t1, T1), (t2, T2), (t3, Tf(t3))], t3

    best = None
    for x0 in ([90.0, 180.0, 0.25], [140.0, 230.0, 0.29]):
        r = minimize(lambda x: -shoot(x, coarse, margin)[1], x0, method="Nelder-Mead",
                     bounds=[(10, 300), (20, 330), (0.0, rmax)],
                     options={"xatol": 1e-2, "fatol": 1e-3, "maxfev": 160,
                              "initial_simplex": [x0, [x0[0] + 30, x0[1], x0[2]],
                                                  [x0[0], x0[1] + 30, x0[2]],
                                                  [x0[0], x0[1], max(0.0, x0[2] - 0.05)]]})
        print("Nelder-Mead from", x0, "->", r.x, -r.fun, r.nfev, "%.0f s" % (time.time() - t_start),
              flush=True)
        if best is None or -r.fun > best[1]:
            best = (r.x, -r.fun)
    x = best[0]
    pts, t3 = shoot(x, fine, margin, spacing=0.25)
    tp = [p[0] for p in pts]
    Tp = [min(p[1], Tmax) for p in pts]
    for i in range(3):
        while abs(Tp[i + 1] - Tp[i]) > rmax * (tp[i + 1] - tp[i]):
            Tp[i + 1] = float(np.nextafter(Tp[i + 1], Tp[i]))
    segs, _ = simulate(fine, list(zip(tp, Tp)), th, cond)
    m = dense_min(fine, segs, th, cond)
    print("final program", tp, Tp, "dense min X %.6f" % m, flush=True)
    assert m >= Xt
    json.dump({"time_day": tp, "temperature_K": Tp}, open(out / "temperature_program.json", "w"),
              indent=2)
    print("done in %.0f s" % (time.time() - t_start))


if __name__ == "__main__":
    main()
