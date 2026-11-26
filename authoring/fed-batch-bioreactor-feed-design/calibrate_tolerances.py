"""Measured basis of the tolerances (author side).

1. Parameter covariance of the convention fit (Gauss-Newton, J^T J at the minimiser) and its
   propagation to the validation-run predictions (1-sigma noise propagation).
2. Numerical spread: refit with a coarser integrator (rtol 1e-6) and with default least-squares
   tolerances; predictions recomputed the same way.
Writes logs/tolerance_basis.json.
"""
import json
import os

import numpy as np
from scipy.optimize import least_squares

from common import HERE, NAMES, TRUTH, load_data, residuals, plant
from make_truth import validation_prediction

KEYS = ["X_final_g_per_L", "S_final_g_per_L", "P_final_g_per_L", "V_final_L", "DO_min_mg_per_L", "t_DO_min_h"]


def main():
    runs, do = load_data()
    with open(os.path.join(TRUTH, "constants.json")) as fh:
        ident = json.load(fh)["identified"]
    th = np.array([ident[n] for n in NAMES])
    J = np.zeros((residuals(th, runs, do).size, len(th)))
    for i in range(len(th)):
        h = th[i] * 1e-5
        tp, tm = th.copy(), th.copy()
        tp[i] += h; tm[i] -= h
        J[:, i] = (residuals(tp, runs, do) - residuals(tm, runs, do)) / (2 * h)
    cov = np.linalg.inv(J.T @ J)
    sd = np.sqrt(np.diag(cov))
    base = validation_prediction(plant.full_constants(dict(zip(NAMES, th))))
    G = np.zeros((len(KEYS), len(th)))
    for i in range(len(th)):
        h = th[i] * 1e-4
        tp, tm = th.copy(), th.copy()
        tp[i] += h; tm[i] -= h
        a = validation_prediction(plant.full_constants(dict(zip(NAMES, tp))))
        b = validation_prediction(plant.full_constants(dict(zip(NAMES, tm))))
        G[:, i] = [(a[k] - b[k]) / (2 * h) for k in KEYS]
    psd = np.sqrt(np.einsum("ij,jk,ik->i", G, cov, G))

    # numerical spread: default least-squares tolerances from a far start
    r = least_squares(residuals, [0.8, 100.0, 0.6, 0.5, 0.06], args=(runs, do),
                      bounds=([0.05, 1.0, 0.05, 0.0, 0.0], [3.0, 1e4, 1.0, 3.0, 0.5]))
    th_def = r.x
    # coarse integrator
    old_rtol, old_atol = plant.RTOL, plant.ATOL.copy()
    plant.RTOL, plant.ATOL = 1e-6, old_atol * 1e3
    r2 = least_squares(residuals, th, args=(runs, do), x_scale=th,
                       bounds=([0.05, 1.0, 0.05, 0.0, 0.0], [3.0, 1e4, 1.0, 3.0, 0.5]), xtol=1e-12, ftol=1e-12)
    th_coarse = r2.x
    pred_coarse = validation_prediction(plant.full_constants(dict(zip(NAMES, th_coarse))))
    plant.RTOL, plant.ATOL = old_rtol, old_atol
    pred_def = validation_prediction(plant.full_constants(dict(zip(NAMES, th_def))))
    out = {
        "theta": dict(zip(NAMES, th.tolist())),
        "theta_sd": dict(zip(NAMES, sd.tolist())),
        "theta_rel_sd": dict(zip(NAMES, (sd / th).tolist())),
        "correlation": (cov / np.outer(sd, sd)).round(3).tolist(),
        "prediction": base,
        "prediction_sd_noise": dict(zip(KEYS, psd.tolist())),
        "theta_default_lsq_rel_dev": dict(zip(NAMES, (th_def / th - 1).tolist())),
        "theta_coarse_rtol_rel_dev": dict(zip(NAMES, (th_coarse / th - 1).tolist())),
        "prediction_default_lsq_dev": {k: pred_def[k] - base[k] for k in KEYS},
        "prediction_coarse_rtol_dev": {k: pred_coarse[k] - base[k] for k in KEYS},
    }
    with open(os.path.join(HERE, "logs", "tolerance_basis.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
