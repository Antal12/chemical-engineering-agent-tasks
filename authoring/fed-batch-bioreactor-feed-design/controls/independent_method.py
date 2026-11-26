"""Independent correct method (written separately from solution/solve.py and tests/plant.py).

Differences from the reference solution:
- model code written from scratch in vector form, integrated with BDF and an analytic Jacobian;
- start values from a graphical analysis of the data (log-linear early growth of the low-sugar run,
  biomass-on-sugar slope), then damped Gauss-Newton (scipy "lm") on log-parameters;
- the DO minimum of the validation run is located with an event on dC/dt = 0 (minimum when dC/dt
  crosses zero upwards), not with a grid search;
- the design optimises the five switching times with a derivative-free simplex search, and each
  segment's feed is set by
  bisection as the largest rate that keeps the segment's DO minimum on a raised limit (DO tracking);
  no gradient-based joint polish.
Usage: python independent_method.py <data_dir> <out_dir>
"""
import csv
import json
import math
import os
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares, minimize

DATA, OUT = sys.argv[1], sys.argv[2]
T0 = time.time()

KS, KM, KO, YPS, MS, YXO, MO, CSAT = 0.20, 0.010, 0.10, 0.55, 0.022, 1.05, 0.023, 7.00


class Kin:
    def __init__(self, mu_max, K_i, Y_xs, alpha, beta):
        self.mm, self.ki, self.yxs, self.a, self.b = mu_max, K_i, Y_xs, alpha, beta

    def specific(self, S, C):
        S = max(S, 0.0)
        C = max(C, 0.0)
        g = C / (KO + C)
        h = S / (KS + S + S * S / self.ki)
        sm = S / (KM + S)
        mu = self.mm * h * g
        nong = sm * g
        qp = self.a * mu + self.b * nong
        qs = mu / self.yxs + qp / YPS + MS * nong
        qo = mu / YXO + MO * nong
        return mu, qp, qs, qo, (g, h, sm, S, C)

    def partials(self, S, C):
        """d(mu, qp, qs, qo)/dS and /dC (analytic; zero outside S > 0, C > 0)."""
        g, h, sm, Sp, Cp = self.specific(S, C)[4]
        if Sp <= 0.0 or Cp <= 0.0:
            return np.zeros(4), np.zeros(4)
        den = KS + Sp + Sp * Sp / self.ki
        dh = (den - Sp * (1.0 + 2.0 * Sp / self.ki)) / den ** 2
        dsm = KM / (KM + Sp) ** 2
        dg = KO / (KO + Cp) ** 2
        dmu_S, dmu_C = self.mm * dh * g, self.mm * h * dg
        dn_S, dn_C = dsm * g, sm * dg
        out = []
        for dmu, dn in ((dmu_S, dn_S), (dmu_C, dn_C)):
            dqp = self.a * dmu + self.b * dn
            dqs = dmu / self.yxs + dqp / YPS + MS * dn
            dqo = dmu / YXO + MO * dn
            out.append(np.array([dmu, dqp, dqs, dqo]))
        return out[0], out[1]


def tank(kin, F, kla, SF):
    def f(t, y):
        X, S, P, C, V = y
        mu, qp, qs, qo, _ = kin.specific(S, C)
        D = F / V
        return np.array([(mu - D) * X, -qs * X + D * (SF - S), qp * X - D * P,
                         kla * (CSAT - C) - 1e3 * qo * X - D * C, F])

    def jac(t, y):
        X, S, P, C, V = y
        mu, qp, qs, qo, _ = kin.specific(S, C)
        dS, dC = kin.partials(S, C)
        D = F / V
        dD = -F / V ** 2
        J = np.zeros((5, 5))
        J[0] = [mu - D, dS[0] * X, 0, dC[0] * X, -dD * X]
        J[1] = [-qs, -dS[2] * X - D, 0, -dC[2] * X, dD * (SF - S)]
        J[2] = [qp, dS[1] * X, -D, dC[1] * X, -dD * P]
        J[3] = [-1e3 * qo, -1e3 * dS[3] * X, 0, -kla - 1e3 * dC[3] * X - D, -dD * C]
        return J
    return f, jac


def held(kin, Ch):
    def f(t, y):
        mu, qp, qs, qo, _ = kin.specific(y[1], Ch)
        return np.array([mu * y[0], -qs * y[0], qp * y[0]])
    return f


def run_tank(kin, y0, segs, kla, SF, events=False, rtol=1e-9):
    y = np.array(y0, float)
    t0 = 0.0
    sols = []
    for d, F in segs:
        if d <= 0:
            continue
        f, jac = tank(kin, F, kla, SF)
        ev = None
        if events:
            ev = lambda t, yy: f(t, yy)[3]
            ev.direction = 1.0
        s = solve_ivp(f, (t0, t0 + d), y, method="BDF", jac=jac, rtol=rtol,
                      atol=[1e-9, 1e-10, 1e-9, 1e-9, 1e-11], dense_output=True, events=ev)
        if s.status != 0:
            raise RuntimeError(s.message)
        sols.append((t0, t0 + d, s))
        y = s.y[:, -1]
        t0 += d
    return y, sols


def read_data():
    rows = list(csv.DictReader(open(os.path.join(DATA, "batch_runs.csv"))))
    cond = json.load(open(os.path.join(DATA, "batch_conditions.json")))
    runs = {}
    for r in rows:
        runs.setdefault(r["run"], []).append([float(r[c]) for c in ("t_h", "X_g_per_L", "S_g_per_L", "P_g_per_L",
                                                                     "sigma_X_g_per_L", "sigma_S_g_per_L",
                                                                     "sigma_P_g_per_L")])
    runs = {k: (np.array(v), cond[k]) for k, v in runs.items()}
    dc = json.load(open(os.path.join(DATA, "do_trace_conditions.json")))
    d = np.array([[float(r["t_h"]), float(r["C_mg_per_L"])] for r in csv.DictReader(open(os.path.join(DATA, "do_trace.csv")))])
    return runs, dc, d


def resid(logp, runs, dc, d):
    kin = Kin(*np.exp(logp))
    out = []
    for name in sorted(runs):
        a, c = runs[name]
        s = solve_ivp(held(kin, c["C_held_mg_per_L"]), (0, a[-1, 0]), [c["X0_g_per_L"], c["S0_g_per_L"], c["P0_g_per_L"]],
                      method="BDF", rtol=1e-9, atol=[1e-9, 1e-10, 1e-9], dense_output=True)
        m = s.sol(a[:, 0])
        out.append(((a[:, 1:4] - m.T) / a[:, 4:7]).ravel())
    y0 = [dc["X0_g_per_L"], dc["S0_g_per_L"], dc["P0_g_per_L"], dc["C0_mg_per_L"], dc["V_L"]]
    _, sols = run_tank(kin, y0, [(d[-1, 0], 0.0)], dc["kLa_per_h"], 0.0)
    out.append((d[:, 1] - sols[0][2].sol(d[:, 0])[3]) / dc["sigma_C_mg_per_L"])
    return np.concatenate(out)


def graphical_start(runs):
    a, c = runs["B1"]
    early = a[a[:, 0] <= 4]
    mu = np.polyfit(early[:, 0], np.log(early[:, 1]), 1)[0] * 1.1
    yxs = (a[-1, 1] - c["X0_g_per_L"]) / (c["S0_g_per_L"] - a[-1, 2]) * 1.3
    ratio = (a[-1, 3]) / (a[-1, 1] - c["X0_g_per_L"])
    a5, c5 = runs["B5"]
    mu5 = np.polyfit(a5[:, 0], np.log(a5[:, 1]), 1)[0]
    # mu5 = mu S/(Ks+S+S^2/Ki) at S ~ S0 -> Ki
    S = c5["S0_g_per_L"]
    ki = S * S / max(mu * S / mu5 - KS - S, 1.0)
    return [mu, ki, min(yxs, 0.9), 0.8 * ratio, 0.03]


def identify(runs, dc, d):
    x0 = graphical_start(runs)
    print(f"[{time.time()-T0:.0f}s] graphical start", np.round(x0, 4), flush=True)
    r = least_squares(resid, np.log(x0), args=(runs, dc, d), method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15,
                      max_nfev=4000)
    th = np.exp(r.x)
    print(f"[{time.time()-T0:.0f}s] LM fit", th, "J =", 2 * r.cost, flush=True)
    return th


def do_min_events(sols):
    best = (np.inf, 0.0)
    for t0, t1, s in sols:
        cands = [(s.y[3, 0], t0), (s.y[3, -1], t1)]
        for te, ye in zip(s.t_events[0], s.y_events[0]):
            cands.append((ye[3], te))
        best = min(best, min(cands))
    return best


def seg_do_min(s, t0, t1):
    tt = np.linspace(t0, t1, max(41, int(400 * (t1 - t0))))
    return float(min(s.sol(tt)[3].min(), s.y[3].min()))


def design(kin, spec, margin=0.003):
    kla, SF, Fmax, tf = spec["kLa_max_per_h"], spec["S_F_g_per_L"], spec["feed_max_L_per_h"], spec["final_time_h"]
    clim = spec["DO_min_mg_per_L"] * (1 + margin)
    y0 = [spec["X0_g_per_L"], spec["S0_g_per_L"], spec["P0_g_per_L"], spec["C0_mg_per_L"], spec["V0_L"]]

    def profile(times):
        t = np.concatenate([[0.0], np.sort(np.clip(times, 0.5, tf - 0.5)), [tf]])
        durs = np.diff(t)
        y = np.array(y0, float)
        tnow, segs = 0.0, []
        for i, dd in enumerate(durs):
            if dd < 1e-6:
                segs.append((dd, 0.0))
                continue
            Vnow = spec["V0_L"] + sum(a * b for a, b in segs)
            cap = max(0.0, (spec["V_max_L"] - 1e-6 - Vnow) / dd)
            def ok(F):
                f, jac = tank(kin, F, kla, SF)
                s = solve_ivp(f, (tnow, tnow + dd), y, method="BDF", jac=jac, rtol=1e-8,
                              atol=[1e-9, 1e-10, 1e-9, 1e-9, 1e-11], dense_output=True)
                return s.status == 0 and seg_do_min(s, tnow, tnow + dd) >= clim, s
            if i == 0:
                F = 0.0
            else:
                lo, hi = 0.0, min(Fmax, cap)
                good, _ = ok(hi)
                if good:
                    F = hi
                else:
                    for _ in range(18):
                        mid = 0.5 * (lo + hi)
                        if ok(mid)[0]:
                            lo = mid
                        else:
                            hi = mid
                    F = lo
            f, jac = tank(kin, F, kla, SF)
            s = solve_ivp(f, (tnow, tnow + dd), y, method="BDF", jac=jac, rtol=1e-8,
                          atol=[1e-9, 1e-10, 1e-9, 1e-9, 1e-11])
            y = s.y[:, -1]
            segs.append((dd, F))
            tnow += dd
        return segs, y

    def negPV(times):
        segs, y = profile(times)
        pen = 0.0 if y[1] <= spec["S_final_max_g_per_L"] * 0.99 else 100.0
        return -y[2] * y[4] + pen

    best = None
    for x0 in ([5.0, 9.0, 14.0, 19.0, 24.0], [5.0, 8.0, 12.0, 17.0, 23.0]):
        r = minimize(negPV, x0, method="Nelder-Mead", options={"xatol": 0.02, "fatol": 1e-4, "maxfev": 120,
                                                               "initial_simplex": None})
        print(f"[{time.time()-T0:.0f}s] simplex search from {x0}: P*V = {-r.fun:.4f} at {np.round(np.sort(r.x), 3)}", flush=True)
        if best is None or r.fun < best[0]:
            best = (r.fun, r.x)
        if time.time() - T0 > 1500:
            break
    segs, _ = profile(best[1])
    out = [(float(a), float(b)) for a, b in segs if a > 1e-6]
    total = math.fsum(a for a, _ in out)
    out[-1] = (out[-1][0] + tf - total, out[-1][1])
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    runs, dc, d = read_data()
    th = identify(runs, dc, d)
    kin = Kin(*th)
    v = json.load(open(os.path.join(DATA, "validation_run.json")))
    y0 = [v["X0_g_per_L"], v["S0_g_per_L"], v["P0_g_per_L"], v["C0_mg_per_L"], v["V0_L"]]
    segs = [(s["duration_h"], s["feed_L_per_h"]) for s in v["segments"]]
    y, sols = run_tank(kin, y0, segs, v["kLa_per_h"], v["S_F_g_per_L"], events=True)
    cmin, tmin = do_min_events(sols)
    pred = {"constants": {"mu_max_per_h": th[0], "K_i_g_per_L": th[1], "Y_xs_g_per_g": th[2],
                          "alpha_g_per_g": th[3], "beta_g_per_g_h": th[4]},
            "validation_run": {"X_final_g_per_L": y[0], "S_final_g_per_L": y[1], "P_final_g_per_L": y[2],
                               "V_final_L": v["V0_L"] + sum(a * b for a, b in segs),
                               "DO_min_mg_per_L": cmin, "t_DO_min_h": tmin}}
    json.dump(json.loads(json.dumps(pred, default=float)), open(os.path.join(OUT, "predictions.json"), "w"), indent=2)
    print(f"[{time.time()-T0:.0f}s] validation", pred["validation_run"], flush=True)
    spec = json.load(open(os.path.join(DATA, "design_spec.json")))
    out = design(kin, spec)
    json.dump({"segments": [{"duration_h": a, "feed_L_per_h": b} for a, b in out]},
              open(os.path.join(OUT, "feed_profile.json"), "w"), indent=2)
    print(f"[{time.time()-T0:.0f}s] design", out, flush=True)


if __name__ == "__main__":
    main()
