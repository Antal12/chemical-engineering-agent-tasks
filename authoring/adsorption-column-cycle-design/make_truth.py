"""Compute the scored truth for adsorption-column-cycle-design (author-side only).

1. Convention constants: minimiser of the stated weighted least-squares objective on the shipped
   lab data, computed with tests/plant.py from two distant starts (they must agree).
2. Expected plant predictions at the convention constants (reference grid, checked on a 2x finer
   grid).
3. Best-known cycle design: the shortest bed that meets both outlet limits when the adsorption
   step equals the regeneration time (the smallest step the cycle allows).

Writes tests/truth/constants.json, tests/truth/expected.json, tests/truth/SHA256SUMS.txt and
calibration/truth_log.json.  Usage:  python make_truth.py
"""
import csv
import hashlib
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import brentq, least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.join(HERE, "..", "..", "tasks", "adsorption-column-cycle-design")
sys.path.insert(0, os.path.join(TASK, "tests"))
import plant  # noqa: E402

DATA = os.path.join(TASK, "environment", "data")
TRUTH = os.path.join(TASK, "tests", "truth")


def load_data():
    iso = {"T": [], "c": [], "q": [], "sigma": []}
    with open(os.path.join(DATA, "isotherms.csv")) as fh:
        for row in csv.DictReader(fh):
            iso["T"].append(float(row["T_K"]))
            iso["c"].append(float(row["c_mol_per_m3"]))
            iso["q"].append(float(row["q_mol_per_kg"]))
            iso["sigma"].append(float(row["sigma_q_mol_per_kg"]))
    iso = {k: np.array(v) for k, v in iso.items()}
    runs = {}
    with open(os.path.join(DATA, "breakthrough_lab.csv")) as fh:
        for row in csv.DictReader(fh):
            r = runs.setdefault(row["run"], {"u_s": float(row["u_s_m_per_s"]), "t_s": [], "y": [],
                                             "sigma": []})
            r["t_s"].append(float(row["t_h"]) * 3600.0)
            r["y"].append(float(row["y_out"]))
            r["sigma"].append(float(row["sigma_y"]))
    runs = [{k: (np.array(v) if isinstance(v, list) else v) for k, v in runs[key].items()}
            for key in sorted(runs)]
    return iso, runs


def to_theta(p):
    return (p[0], float(np.exp(p[1])), p[2] * 1.0e4, float(np.exp(p[3])))


def to_p(theta):
    return np.array([theta[0], np.log(theta[1]), theta[2] / 1.0e4, np.log(theta[3])])


def fit(iso, runs, start, n_cells=None):
    fun = lambda p: plant.convention_residuals(to_theta(p), iso, runs, n_cells=n_cells)  # noqa
    res = least_squares(fun, to_p(start), method="trf", x_scale="jac", diff_step=1e-5,
                        xtol=1e-13, ftol=1e-13, gtol=1e-12, max_nfev=400)
    return to_theta(res.x), float(np.sum(res.fun ** 2)), res


def best_design(theta, n_cells=None):
    lim_p, lim_a = plant.CYCLE["y_peak_max"], plant.CYCLE["y_avg_max"]

    def g(L):
        d = plant.evaluate_design(theta, L, plant.regeneration_time_h(L), n_cells=n_cells)
        return max(d["y_peak"] / lim_p - 1.0, d["y_avg"] / lim_a - 1.0)

    L_best = brentq(g, 0.40, 1.0, xtol=1e-7)
    # brentq may stop just on the infeasible side; step outward to the first feasible length.
    while g(L_best) > 0.0:
        L_best += 1e-7
    return L_best


def sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def main():
    t0 = time.time()
    iso, runs = load_data()
    starts = [(3.0, 60.0, -30000.0, 1.5e-3), (4.5, 250.0, -60000.0, 1.5e-4)]
    fits = [fit(iso, runs, s) for s in starts]
    for th, cost, res in fits:
        print("fit", th, cost, res.nfev, res.status)
    (thA, costA, resA), (thB, costB, resB) = fits
    rel = np.abs(np.array(thA) - np.array(thB)) / np.abs(np.array(thA))
    print("two-start relative disagreement", rel)
    assert np.all(rel < 1e-5), "two starts disagree"
    theta = thA if costA <= costB else thB

    # Grid check of the identification: refit on a 0.25 mm lab grid.
    th_fine, cost_fine, _ = fit(iso, runs, theta, n_cells=400)
    grid_rel = (np.abs(np.array(th_fine) - np.array(theta)) / np.abs(np.array(theta))).tolist()
    print("refit on 0.25 mm grid, relative change", grid_rel)

    # Noise-propagated (linearised) standard errors of the constants, for the README.
    J = resA.jac if costA <= costB else resB.jac
    cov_p = np.linalg.inv(J.T @ J)
    se_p = np.sqrt(np.diag(cov_p))
    se_rel = {"q_max": se_p[0] / theta[0], "K_ref": se_p[1], "dH": se_p[2] * 1e4 / abs(theta[2]),
              "k_ldf": se_p[3]}

    pred = plant.plant_prediction(theta)
    pred_fine = plant.plant_prediction(theta, n_cells=3200)
    print("prediction", pred)
    print("prediction 0.25 mm", pred_fine)

    L_best = best_design(theta)
    t_best = plant.regeneration_time_h(L_best)
    d_best = plant.evaluate_design(theta, L_best, t_best)
    d_best_fine = plant.evaluate_design(theta, L_best, t_best, n_cells=2 * plant.n_cells_for(L_best))
    print("best design", L_best, t_best, d_best, d_best_fine)

    constants = {"q_max_mol_per_kg": theta[0], "K_ref_m3_per_mol": theta[1],
                 "dH_ads_J_per_mol": theta[2], "k_ldf_per_s": theta[3]}
    expected = {
        "constants": constants,
        "plant_prediction": pred,
        "best_design": {"bed_length_m": L_best, "adsorption_step_h": t_best,
                        "productivity_m3_per_kg_h": d_best["productivity"],
                        "y_peak": d_best["y_peak"], "y_avg": d_best["y_avg"]},
    }
    os.makedirs(TRUTH, exist_ok=True)
    with open(os.path.join(TRUTH, "constants.json"), "w") as fh:
        json.dump(constants, fh, indent=2)
        fh.write("\n")
    with open(os.path.join(TRUTH, "expected.json"), "w") as fh:
        json.dump(expected, fh, indent=2)
        fh.write("\n")
    tests_dir = os.path.join(TASK, "tests")
    names = ["truth/constants.json", "truth/expected.json", "plant.py"]
    with open(os.path.join(TRUTH, "SHA256SUMS.txt"), "w") as fh:
        for n in names:
            fh.write(f"{sha256(os.path.join(tests_dir, n))}  {n}\n")

    log = {"fits": [{"start": s, "theta": list(f[0]), "cost": f[1], "nfev": int(f[2].nfev)}
                    for s, f in zip(starts, fits)],
           "two_start_relative_disagreement": rel.tolist(),
           "refit_0p25mm_relative_change": grid_rel, "cost_0p25mm": cost_fine,
           "linearised_standard_error_relative": se_rel,
           "prediction": pred, "prediction_0p25mm": pred_fine,
           "best_design": expected["best_design"], "best_design_finer_grid": d_best_fine,
           "n_residuals": int(J.shape[0]), "runtime_s": time.time() - t0}
    os.makedirs(os.path.join(HERE, "calibration"), exist_ok=True)
    with open(os.path.join(HERE, "calibration", "truth_log.json"), "w") as fh:
        json.dump(log, fh, indent=2)
        fh.write("\n")
    print("done in", time.time() - t0, "s")


if __name__ == "__main__":
    main()
