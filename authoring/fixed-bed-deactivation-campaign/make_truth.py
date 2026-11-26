"""Compute the scored truth with tests/plant.py and write tests/truth/.

1. Convention constants: weighted least squares of the stated convention on the shipped lab data,
   from two different starts (they must agree), at N_AXIAL = 400, and a grid check at 800.
2. Linearised parameter covariance (J^T J)^-1 and its propagation to every scored prediction
   (the noise basis of the tolerances).
3. Predictions for the stated operating plan.
4. Best-known temperature program: multi-start SLSQP (design_opt.py), made exactly feasible for
   the continuous conversion check, and the 2- and 3-point optima for comparison.
5. truth files + SHA256SUMS.txt (truth files, plant model, test module, decision script).

Run:  python make_truth.py            (about 3 minutes on 2 CPUs)
"""
import hashlib
import json
import time

import numpy as np

import design_opt
from common import (NAMES, PKG, TRUTH, fit_convention, load_industrial, load_lab, p_from_theta,
                    plant, theta_from_p)

STARTS = ([np.log(1.0), 70.0, np.log(3.0), 120.0, 1.2],
          [np.log(3.0), 110.0, np.log(0.5), 180.0, 2.2])
PRED_KEYS = ["t_0_day", "t_90_day", "t_180_day", "t_270_day", "t_300_day"]
ACT_KEYS = ["inlet", "middle", "outlet"]
ACT_ZETA = [0.0, 0.5, 1.0]

# Stated tolerances (instruction.md). Rule: half of the linearised one-standard-error uncertainty
# that the lab-data noise puts on each quantity (printed as "one-sigma" below), rounded down to one
# significant digit; conversions never tighter than 0.001, which is more than 100x the spread
# between independent correct implementations (README calibration).
TOL = {
    "constants": {"k_ref_m3_per_kg_s": {"rel": 0.0005}, "E_J_per_mol": {"abs": 70.0},
                  "kd_ref_per_day": {"rel": 0.009}, "Ed_J_per_mol": {"abs": 900.0},
                  "d": {"abs": 0.05}},
    "exit_conversion_abs": {"t_0_day": 0.001, "t_90_day": 0.001, "t_180_day": 0.002,
                            "t_270_day": 0.006, "t_300_day": 0.01},
    "activity_abs": {"inlet": 0.009, "middle": 0.01, "outlet": 0.01},
}
GAP = 0.010   # run length must be >= (1 - GAP) * best-known run length


def predictions(theta, spec, bed, n_axial=plant.N_AXIAL):
    plan = spec["operating_plan"]
    run = plant.ProgramRun(plan["time_day"], plan["temperature_K"], theta, bed, n_axial=n_axial)
    X = {k: run.conversion(t) for k, t in zip(PRED_KEYS, spec["prediction_times_day"])}
    t_end = plan["time_day"][-1]
    a = {k: run.activity(t_end, z) for k, z in zip(ACT_KEYS, ACT_ZETA)}
    return X, a


def pred_vector(theta, spec, bed):
    X, a = predictions(theta, spec, bed)
    return np.array([X[k] for k in PRED_KEYS] + [a[k] for k in ACT_KEYS])


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    t_start = time.time()
    runs, points = load_lab()
    spec, bed = load_industrial()
    lim = spec["design_limits"]

    # 1. convention constants
    fits = []
    for p0 in STARTS:
        res = fit_convention(runs, points, np.array(p0, float))
        fits.append(res)
        print("start", p0, "->", theta_from_p(res.x), "S =", 2 * res.cost, "nfev", res.nfev)
    best = min(fits, key=lambda r: r.cost)
    theta = theta_from_p(best.x)
    agree = [abs(theta_from_p(f.x)[i] - theta[i]) / abs(theta[i]) for f in fits for i in range(5)]
    print("max relative disagreement between starts:", max(agree))
    res800 = fit_convention(runs, points, best.x, n_axial=800)
    theta800 = theta_from_p(res800.x)
    grid_rel = [abs(theta800[i] - theta[i]) / abs(theta[i]) for i in range(5)]
    print("grid check N=800 vs 400, relative:", grid_rel)

    # 2. covariance and propagation (in optimiser variables p)
    r0 = plant.lab_residuals(theta, runs, points)
    J = np.empty((len(points), 5))
    steps = np.array([1e-4, 1e-2, 1e-4, 1e-2, 1e-4])
    for j in range(5):
        dp = np.zeros(5)
        dp[j] = steps[j]
        rp = plant.lab_residuals(theta_from_p(best.x + dp), runs, points)
        rm = plant.lab_residuals(theta_from_p(best.x - dp), runs, points)
        J[:, j] = (rp - rm) / (2 * steps[j])
    cov = np.linalg.inv(J.T @ J)
    sd_p = np.sqrt(np.diag(cov))
    sd_const = {NAMES[0]: {"rel": sd_p[0]}, NAMES[1]: {"abs": sd_p[1] * 1e3},
                NAMES[2]: {"rel": sd_p[2]}, NAMES[3]: {"abs": sd_p[3] * 1e3}, NAMES[4]: {"abs": sd_p[4]}}
    print("one-sigma constants:", sd_const)
    G = np.empty((8, 5))
    for j in range(5):
        dp = np.zeros(5)
        dp[j] = steps[j]
        G[:, j] = (pred_vector(theta_from_p(best.x + dp), spec, bed)
                   - pred_vector(theta_from_p(best.x - dp), spec, bed)) / (2 * steps[j])
    sd_pred = np.sqrt(np.einsum("ij,jk,ik->i", G, cov, G))
    print("one-sigma predictions:", dict(zip(PRED_KEYS + ACT_KEYS, np.round(sd_pred, 5))))

    # 3. predictions
    X, a = predictions(theta, spec, bed)
    print("predictions X:", X, "\nactivity:", a)

    # 4. best-known design
    T_fresh = None
    lo, hi = 600.0, 700.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if 1.0 - np.exp(-bed.damkohler(mid, theta[0], theta[1])) >= lim["X_target"]:
            hi = mid
        else:
            lo = mid
    T_fresh = hi
    rng = np.random.default_rng(7)
    starts = []
    for _ in range(8):
        t3 = rng.uniform(300, 335)
        f1, f2 = np.sort(rng.uniform(0.2, 0.92, 2))
        T1 = T_fresh + f1 * (700 - T_fresh) * rng.uniform(0.3, 0.8)
        T2 = T1 + (700 - T1) * rng.uniform(0.2, 0.8)
        starts.append([T_fresh + 0.05, T1, T2, 699.0, f1 * t3, f2 * t3, t3])
    designs = []
    for v0 in starts:
        res, (tp, Tp) = design_opt.optimise(theta, bed, lim, v0)
        tq, Tq, m = design_opt.polish_feasible(theta, bed, lim, tp, Tp)
        xmin = design_opt.exact_check(tq, Tq, theta, bed, lim)[0]
        designs.append((tq[-1], tq, Tq, xmin))
        print("design start -> t_end %.6f (SLSQP %.6f, margin %g) min X %.10f"
              % (tq[-1], tp[-1], m, xmin), flush=True)
    designs.sort(key=lambda d: -d[0])
    t_best, tp_best, Tp_best, xmin_best = designs[0]
    assert xmin_best >= lim["X_target"] and design_opt.ramp_ok(tp_best, Tp_best, lim)
    spread = designs[0][0] - designs[-1][0]
    others = {}
    for n, v0 in [(2, [T_fresh + 0.05, 700.0, 290.0]), (3, [T_fresh + 0.05, 665.0, 700.0, 200.0, 315.0])]:
        res, (tp, Tp) = design_opt.optimise(theta, bed, lim, v0, n_points=n)
        others[f"{n}_point_optimum_day"] = float(tp[-1])
    print("best-known t_end %.4f; spread over starts %.4f; others %s" % (t_best, spread, others))

    # 5. write truth
    TRUTH.mkdir(parents=True, exist_ok=True)
    constants = {"convention_constants": dict(zip(NAMES, theta)),
                 "weighted_sum_of_squares": float(np.sum(r0 ** 2)),
                 "n_points": len(points),
                 "one_sigma": sd_const,
                 "starts_max_relative_disagreement": float(max(agree)),
                 "grid_800_vs_400_max_relative": float(max(grid_rel))}
    expected = {"constants": dict(zip(NAMES, theta)),
                "exit_conversion": X, "activity_at_300_day": a,
                "tolerances": TOL,
                "one_sigma_predictions": dict(zip(PRED_KEYS + ACT_KEYS, map(float, sd_pred)))}
    design = {"limits": lim, "industrial_bed": {"bed": spec["bed"], "feed": spec["feed"]},
              "best_known": {"time_day": tp_best, "temperature_K": Tp_best,
                                            "run_length_day": t_best, "min_conversion": xmin_best},
              "required_fraction_of_best": 1.0 - GAP,
              "required_run_length_day": (1.0 - GAP) * t_best,
              "comparison": others,
              "fresh_bed_minimum_temperature_K": T_fresh}
    for name, obj in [("constants.json", constants), ("expected.json", expected), ("design.json", design)]:
        with open(TRUTH / name, "w") as fh:
            json.dump(obj, fh, indent=2)
            fh.write("\n")
    write_manifest()
    print("done in %.0f s" % (time.time() - t_start))


def write_manifest():
    tests = PKG / "tests"
    files = ["truth/constants.json", "truth/expected.json", "truth/design.json", "plant.py",
             "test_outputs.py", "decide.py"]
    lines = [f"{sha256(tests / f)}  {f}" for f in files if (tests / f).exists()]
    (TRUTH / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--manifest-only":
        write_manifest()
    else:
        main()
