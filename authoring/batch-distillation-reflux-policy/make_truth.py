"""Compute the scored truth for the batch rectifier task with tests/plant.py.

1. Convention minimiser (weighted least squares over bubble T, vapour y and pilot xD residuals)
   from two starts that must agree.
2. Constant-reflux predictions at the minimiser, and their standard deviations propagated from
   the data noise through the convention's Jacobian (basis for the stated tolerances).
3. Best-known minimum batch time for at most four segments (plus 1, 2, 3 and 8 segments for the
   README), using the fixed-endpoint formulation: with purity and recovery both active, the
   total distillate and the final still composition are fixed.
4. truth/constants.json, truth/expected.json and truth/SHA256SUMS.txt.

Usage: python make_truth.py <task package dir> [--quick | --sums-only]
  --quick      fit and predictions only (no design search, no truth files except constants)
  --sums-only  rewrite truth/SHA256SUMS.txt only (after editing test_outputs.py or decide.py)
"""
import csv
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import brentq, least_squares, minimize

PKG = os.path.abspath(sys.argv[1])
sys.path.insert(0, os.path.join(PKG, "tests"))
import plant  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SIG_T, SIG_Y, SIG_XD = 0.15, 0.006, 0.004
PILOT = dict(S0=25.0, x0=0.40, V=10.0, R=2.0)
PRED = dict(S0=80.0, x0=0.35, V=30.0, R=3.5, D_at=(0, 6, 12, 18, 24), D_end=24.0, level=0.90)
DESIGN = dict(S0=100.0, x0=0.45, V=40.0, R_min=1.0, R_max=30.0, max_segments=4,
              min_segment_h=0.25, S_min=20.0, purity_min=0.95, recovery_min=0.92,
              time_gap=0.03)
# Stated tolerances (absolute). Basis recorded in calibration/tolerance_basis.json.
TOL = dict(A12=0.004, A21=0.012, E_MV=0.006, xD=0.0015, xS_end=0.0008, xD_average=0.0015,
           t_xD_090_h=0.025)


def load_data():
    d = os.path.join(PKG, "environment", "data")
    with open(os.path.join(d, "vle_txy.csv")) as fh:
        rows = list(csv.DictReader(fh))
    vle = dict(x=[float(r["x_A"]) for r in rows], T=[float(r["T_degC"]) for r in rows],
               y=[float(r["y_A"]) for r in rows], sigma_T=SIG_T, sigma_y=SIG_Y)
    with open(os.path.join(d, "pilot_run.csv")) as fh:
        rows = list(csv.DictReader(fh))
    pilot = dict(PILOT, Dc=[float(r["distillate_collected_kmol"]) for r in rows],
                 xD=[float(r["xD_A"]) for r in rows], sigma_xD=SIG_XD)
    return vle, pilot


def fit(vle, pilot):
    fits = []
    for start in ((0.1, 0.3, 0.9), (1.2, 1.4, 0.35)):
        r = least_squares(lambda th: plant.residuals(th, vle, pilot), start,
                          bounds=([0, 0, 0.05], [3, 3, 1]), x_scale=[0.1, 0.1, 0.1],
                          xtol=1e-15, ftol=1e-15, gtol=1e-15, diff_step=1e-6)
        fits.append(r)
        print(f"start {start}: {r.x.tolist()}  J = {2 * r.cost:.8f}  nfev {r.nfev}", flush=True)
    a, b = fits
    assert np.max(np.abs(a.x - b.x)) < 1e-7, "the two starts disagree"
    best = min(fits, key=lambda r: r.cost)
    J = np.array(best.jac)
    cov = np.linalg.inv(J.T @ J)
    return tuple(float(v) for v in best.x), 2 * best.cost, cov, a.x, b.x


def predictions(th):
    p = PRED
    res, xd = plant.constant_reflux_profile(p["S0"], p["x0"], p["V"], p["R"], th,
                                            list(p["D_at"]), p["D_end"])
    dc = plant.xd_crossing(res, p["R"], th, p["level"])
    out = {f"xD_at_Dc_{d}": v for d, v in zip(p["D_at"], xd)}
    out["xS_end"] = res["xS"]
    out["xD_average"] = res["avg_xD"]
    out["t_xD_090_h"] = dc * (p["R"] + 1.0) / p["V"]
    return out


def propagate(th, cov):
    base = predictions(th)
    keys = list(base)
    G = np.zeros((len(keys), 3))
    for j in range(3):
        h = 1e-4
        tp, tm = list(th), list(th)
        tp[j] += h
        tm[j] -= h
        fp, fm = predictions(tuple(tp)), predictions(tuple(tm))
        G[:, j] = [(fp[k] - fm[k]) / (2 * h) for k in keys]
    sd = np.sqrt(np.einsum("ij,jk,ik->i", G, cov, G))
    return dict(zip(keys, sd.tolist()))


# ----------------------------------------------------------------------------- design
def end_targets(margin):
    d = DESIGN
    p, r = d["purity_min"] + margin, d["recovery_min"] + margin
    n_a = r * d["S0"] * d["x0"]
    D_tot = n_a / p
    return D_tot, (d["S0"] * d["x0"] - n_a) / (d["S0"] - D_tot)


def surrogate(th):
    xs_grid = np.r_[np.linspace(0.01, 0.10, 46)[:-1], np.linspace(0.10, 0.50, 121)]
    lr_grid = np.linspace(0.0, math.log(30.0), 60)
    Z = np.array([[plant.distillate_composition(xs, math.exp(lr), th) for lr in lr_grid]
                  for xs in xs_grid])
    spl = RectBivariateSpline(xs_grid, lr_grid, Z, kx=3, ky=3)
    return lambda xs, R: float(spl(xs, math.log(R))[0, 0])


def xs_end_rk4(Rs, bnd, xd_fn, steps=80):
    S0, xs = DESIGN["S0"], DESIGN["x0"]
    for R, a, b in zip(Rs, bnd[:-1], bnd[1:]):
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


def plant_run(Rs, bnd, th):
    d = DESIGN
    segs = [(R, (R + 1.0) * (b - a) / d["V"]) for R, a, b in zip(Rs, bnd[:-1], bnd[1:])]
    return plant.run_batch(d["S0"], d["x0"], d["V"], segs, th)


def best_policy(th, sur, K, margin=1e-9):
    d = DESIGN
    D_tot, xs_f = end_targets(margin)
    if K == 1:
        R = brentq(lambda R: plant_run([R], [0.0, D_tot], th)["xS"] - xs_f, 2.0, 20.0,
                   xtol=1e-13)
        R += 1e-9
        res = plant_run([R], [0.0, D_tot], th)
        return [R], [0.0, D_tot], res

    def split(u):
        return u[:K], np.r_[0.0, u[K:], D_tot]

    def obj(u):
        Rs, bnd = split(u)
        return float(np.sum((Rs + 1.0) * np.diff(bnd)) / d["V"])

    def con(u):
        Rs, bnd = split(u)
        dur = (Rs + 1.0) * np.diff(bnd) / d["V"]
        return np.r_[(xs_f - xs_end_rk4(Rs, bnd, sur)) * 1e3, dur - d["min_segment_h"] - 1e-6,
                     np.diff(bnd) - 1e-3]

    best = None
    for lo, hi in ((2.0, 12.0), (3.0, 8.0), (4.0, 6.0), (1.5, 20.0)):
        for w in ("even", "front"):
            frac = np.linspace(0, 1, K + 1)[1:-1] if w == "even" else \
                1.0 - (1.0 - np.linspace(0, 1, K + 1)[1:-1]) ** 2
            u0 = np.r_[np.geomspace(lo, hi, K), D_tot * frac]
            r = minimize(obj, u0, method="SLSQP",
                         bounds=[(d["R_min"], d["R_max"])] * K + [(0.1, D_tot - 0.1)] * (K - 1),
                         constraints=[{"type": "ineq", "fun": con}],
                         options=dict(maxiter=800, ftol=1e-13, eps=1e-7))
            ok = bool(np.all(con(r.x) >= -1e-7))
            if ok and (best is None or obj(r.x) < best[1]):
                best = (r.x, obj(r.x))
    u = best[0]
    Rs, bnd = split(u)

    def gap(RK):
        return plant_run(np.r_[Rs[:-1], RK], bnd, th)["xS"] - xs_f

    RK = brentq(gap, max(1.0, Rs[-1] - 1.0), min(30.0, Rs[-1] + 1.0), xtol=1e-13) + 1e-9
    Rs = np.r_[Rs[:-1], RK]
    return list(Rs), list(bnd), plant_run(Rs, bnd, th)


def sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def write_sums():
    files = ["truth/constants.json", "truth/expected.json", "plant.py", "test_outputs.py",
             "decide.py"]
    with open(os.path.join(PKG, "tests", "truth", "SHA256SUMS.txt"), "w") as fh:
        for f in files:
            fh.write(f"{sha256(os.path.join(PKG, 'tests', f))}  {f}\n")


def main():
    if "--sums-only" in sys.argv:
        write_sums()
        return
    quick = "--quick" in sys.argv
    t0 = time.time()
    vle, pilot = load_data()
    th, J, cov, xa, xb = fit(vle, pilot)
    se = np.sqrt(np.diag(cov))
    print("convention minimiser", th, "J", J, "se", se, flush=True)
    pred = predictions(th)
    sd = propagate(th, cov)
    for k in pred:
        print(f"  {k:12s} {pred[k]:.8f}  sd {sd[k]:.6f}")
    design_runs = {}
    if not quick:
        sur = surrogate(th)
        for K in (1, 2, 3, 4, 8):
            t1 = time.time()
            Rs, bnd, res = best_policy(th, sur, K)
            design_runs[K] = dict(R=Rs, Dc_bounds=bnd, t=res["t"], purity=res["avg_xD"],
                                  recovery=res["recovery"], S_end=res["S"])
            print(f"K={K}: t = {res['t']:.6f} h purity {res['avg_xD']:.10f} recovery "
                  f"{res['recovery']:.10f} R {np.round(Rs, 4).tolist()} "
                  f"({time.time() - t1:.0f} s)", flush=True)
    truth = os.path.join(PKG, "tests", "truth")
    os.makedirs(truth, exist_ok=True)
    cal = os.path.join(HERE, "calibration")
    os.makedirs(cal, exist_ok=True)
    with open(os.path.join(truth, "constants.json"), "w") as fh:
        json.dump({"A12": th[0], "A21": th[1], "E_MV": th[2], "objective_J": J,
                   "n_residuals": 2 * len(vle["x"]) + len(pilot["xD"])}, fh, indent=2)
    if quick:
        return
    t_best = min(design_runs[K]["t"] for K in (2, 3, 4))  # all are feasible 4-segment designs
    expected = {
        "prediction": pred,
        "tolerances": TOL,
        "design": dict(DESIGN, t_best_h=t_best),
    }
    with open(os.path.join(truth, "expected.json"), "w") as fh:
        json.dump(expected, fh, indent=2)
    with open(os.path.join(cal, "tolerance_basis.json"), "w") as fh:
        json.dump({"standard_errors": dict(zip(("A12", "A21", "E_MV"), se.tolist())),
                   "prediction_sd_from_noise": sd, "start_a": list(xa), "start_b": list(xb),
                   "design_optima": {str(k): v for k, v in design_runs.items()}}, fh, indent=2)
    write_sums()
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
