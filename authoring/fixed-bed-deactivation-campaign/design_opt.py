"""Author-side optimiser for the best-known temperature program (uses tests/plant.py).

Variables v = (T0, T1, T2, T3, t1, t2, t3) of a 4-point piecewise-linear program with t0 = 0.
Maximise t3 subject to: X(t) >= X_target at K equally spaced instants of every segment (the
instants move with the design), the ramp-rate limit, temperature bounds and increasing times.
SLSQP from many starts; the best design is then made exactly feasible for the continuous check
(plant.ProgramRun.min_conversion at the full grid) by polish_feasible().
"""
import math

import numpy as np
from scipy.optimize import minimize

from common import plant


def segment_minima(tp, Tp, theta, bed, n_axial=100, spacing=0.25):
    run = plant.ProgramRun(tp, Tp, theta, bed, n_axial=n_axial, rtol=1e-9, atol=1e-12)
    mins = []
    for t0, t1, Tf, s in run.segments:
        n = max(41, int(math.ceil((t1 - t0) / spacing)) + 1)
        tt = np.linspace(t0, t1, n)
        X = plant._conversion(run.grid, s(tt), Tf(tt), run.theta, bed)
        j = int(np.argmin(X))
        m = X[j]
        if 0 < j < n - 1:   # parabolic refinement of an interior minimum
            y0, y1, y2 = X[j - 1], X[j], X[j + 1]
            den = y0 - 2 * y1 + y2
            if den > 0:
                m = y1 - (y2 - y0) ** 2 / (8 * den)
        mins.append(m)
    return np.array(mins)


def sampled_conversion(tp, Tp, theta, bed, n_axial=100, K=31):
    """X at K equally spaced instants of every segment (the instants move with the design)."""
    run = plant.ProgramRun(tp, Tp, theta, bed, n_axial=n_axial, rtol=1e-9, atol=1e-12)
    out = []
    for t0, t1, Tf, s in run.segments:
        tt = np.linspace(t0, t1, K)
        out.append(plant._conversion(run.grid, s(tt), Tf(tt), run.theta, bed))
    return np.concatenate(out)


def optimise(theta, bed, lim, v0, n_axial=100, margin=0.0, maxiter=300, K=31, n_points=4):
    """SLSQP on an n_points program; variables (T0..T_{n-1}, t1..t_{n-1})."""
    n = n_points
    Xt = lim["X_target"] + margin
    r = lim["max_ramp_K_per_day"]
    unpack = lambda v: (np.concatenate([[0.0], v[n:]]), np.asarray(v[:n]))
    cache = {}

    def xs(v):
        key = tuple(np.round(v, 12))
        if key not in cache:
            tp, Tp = unpack(v)
            if np.any(np.diff(tp) <= 0):
                cache[key] = np.full(K * (n - 1), -1.0)
            else:
                cache[key] = sampled_conversion(tp, Tp, theta, bed, n_axial, K)
        return cache[key]

    cons = [{"type": "ineq", "fun": lambda v: (xs(v) - Xt) * 100.0}]
    for i in range(n - 1):
        cons.append({"type": "ineq", "fun": lambda v, i=i: r * (unpack(v)[0][i + 1] - unpack(v)[0][i])
                     - (unpack(v)[1][i + 1] - unpack(v)[1][i])})
        cons.append({"type": "ineq", "fun": lambda v, i=i: r * (unpack(v)[0][i + 1] - unpack(v)[0][i])
                     + (unpack(v)[1][i + 1] - unpack(v)[1][i])})
        cons.append({"type": "ineq", "fun": lambda v, i=i: unpack(v)[0][i + 1] - unpack(v)[0][i] - 0.5})
    bounds = [(lim["T_min_K"], lim["T_max_K"])] * n + [(0.5, lim["max_end_time_day"])] * (n - 1)
    res = minimize(lambda v: -v[-1] / 100.0, np.asarray(v0, float), method="SLSQP", bounds=bounds,
                   constraints=cons, options={"maxiter": maxiter, "ftol": 1e-12})
    return res, unpack(res.x)


def exact_check(tp, Tp, theta, bed, lim):
    run = plant.ProgramRun(tp, Tp, theta, bed)
    return run.min_conversion()


def ramp_ok(tp, Tp, lim):
    r = lim["max_ramp_K_per_day"]
    return all(abs(Tp[i + 1] - Tp[i]) <= r * (tp[i + 1] - tp[i]) for i in range(len(tp) - 1))


def snap(tp, Tp, lim):
    """Temperatures into bounds and every ramp exactly within the limit (floating-point safe)."""
    tp = [float(v) for v in tp]
    Tp = [min(max(float(v), lim["T_min_K"]), lim["T_max_K"]) for v in Tp]
    r = lim["max_ramp_K_per_day"]
    for i in range(len(tp) - 1):
        dt, dT = tp[i + 1] - tp[i], Tp[i + 1] - Tp[i]
        if abs(dT) > r * dt:
            Tp[i + 1] = Tp[i] + math.copysign(r * dt, dT)
        while abs(Tp[i + 1] - Tp[i]) > r * (tp[i + 1] - tp[i]):
            Tp[i + 1] = float(np.nextafter(Tp[i + 1], Tp[i]))
    return tp, Tp


def polish_feasible(theta, bed, lim, tp, Tp, margins=(0.0, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5)):
    """Make an SLSQP design exactly feasible for the continuous check at the full plant grid:
    re-optimise from it with a growing conversion margin until the check holds."""
    n = len(tp)
    for m in margins:
        if m > 0.0:
            v = list(Tp) + list(tp[1:])
            res, (tp, Tp) = optimise(theta, bed, lim, v, margin=m, n_points=n)
        tq, Tq = snap(tp, Tp, lim)
        if exact_check(tq, Tq, theta, bed, lim)[0] >= lim["X_target"]:
            return tq, Tq, m
    raise RuntimeError("could not make the design feasible")
