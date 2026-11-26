"""Noise propagation for the README tolerance table (author-side only).

Linearised covariance of the convention constants from the weighted residual Jacobian at the
minimiser, propagated to the plant predictions and to the shortest feasible bed length.
Writes calibration/sensitivity.json.  Usage: python sensitivity.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_truth as mt  # noqa: E402

plant = mt.plant


def main():
    iso, runs = mt.load_data()
    c = json.load(open(os.path.join(mt.TRUTH, "constants.json")))
    theta = (c["q_max_mol_per_kg"], c["K_ref_m3_per_mol"], c["dH_ads_J_per_mol"], c["k_ldf_per_s"])
    p0 = mt.to_p(theta)
    h = np.array([1e-4 * p0[0], 1e-4, 1e-4, 1e-4])

    def central(fun):
        cols = []
        for j in range(4):
            e = np.zeros(4)
            e[j] = h[j]
            cols.append((np.asarray(fun(p0 + e)) - np.asarray(fun(p0 - e))) / (2 * h[j]))
        return np.array(cols).T

    J = central(lambda p: plant.convention_residuals(mt.to_theta(p), iso, runs))
    cov = np.linalg.inv(J.T @ J)
    keys = ["t05_h", "t50_h", "z50_m", "mtz_width_m"]
    base = plant.plant_prediction(theta)
    G = central(lambda p: [plant.plant_prediction(mt.to_theta(p))[k] for k in keys])
    se_pred = {k: float(np.sqrt(G[i] @ cov @ G[i])) for i, k in enumerate(keys)}
    L0 = mt.best_design(theta)
    gL = central(lambda p: [mt.best_design(mt.to_theta(p))]).ravel()
    se_L = float(np.sqrt(gL @ cov @ gL))
    out = {"prediction": base, "se_prediction": se_pred,
           "se_prediction_relative": {k: se_pred[k] / abs(base[k]) for k in keys},
           "L_best": L0, "se_L_best": se_L, "se_L_best_relative": se_L / L0,
           "correlation": (cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov)))).tolist()}
    print(json.dumps(out, indent=2))
    with open(os.path.join(HERE, "calibration", "sensitivity.json"), "w") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")


if __name__ == "__main__":
    main()
