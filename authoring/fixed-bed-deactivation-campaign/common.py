"""Shared author-side helpers: data loading and the identification convention with tests/plant.py."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1] / "tasks" / "fixed-bed-deactivation-campaign"
DATA = PKG / "environment" / "data"
TRUTH = PKG / "tests" / "truth"
sys.path.insert(0, str(PKG / "tests"))
import plant  # noqa: E402

NAMES = ["k_ref_m3_per_kg_s", "E_J_per_mol", "kd_ref_per_day", "Ed_J_per_mol", "d"]


def load_lab(data_dir=DATA):
    runs = {}
    with open(Path(data_dir) / "lab_runs.csv") as fh:
        for r in csv.DictReader(fh):
            runs[r["run_id"]] = {"kind": r["kind"], "T_K": float(r["T_K"]), "P_bar": float(r["P_bar"]),
                                 "y_A": float(r["y_A_feed"]), "F_umol_s": float(r["F_total_umol_s"]),
                                 "W_g": float(r["W_cat_g"])}
    points = []
    with open(Path(data_dir) / "lab_conversion.csv") as fh:
        for r in csv.DictReader(fh):
            points.append((r["run_id"], float(r["t_day"]), float(r["X_A"]), float(r["sigma_X"])))
    return runs, points


def load_industrial(data_dir=DATA):
    with open(Path(data_dir) / "industrial_bed.json") as fh:
        spec = json.load(fh)
    b, f = spec["bed"], spec["feed"]
    bed = plant.Bed.from_geometry(b["length_m"], b["diameter_m"], b["bulk_density_kg_m3"],
                                  f["total_molar_flow_mol_s"], f["pressure_bar"] * 1e5, f["y_A"])
    return spec, bed


def theta_from_p(p):
    """Optimiser variables -> constants: (ln k_ref/1e-4, E/1e3, ln kd_ref/1e-3, Ed/1e3, d)."""
    return (float(np.exp(p[0]) * 1e-4), float(p[1] * 1e3), float(np.exp(p[2]) * 1e-3),
            float(p[3] * 1e3), float(p[4]))


def p_from_theta(th):
    return np.array([np.log(th[0] / 1e-4), th[1] / 1e3, np.log(th[2] / 1e-3), th[3] / 1e3, th[4]])


def fit_convention(runs, points, p0, n_axial=plant.N_AXIAL, verbose=0):
    """Weighted least squares of the stated convention with plant.py numerics."""
    fun = lambda p: plant.lab_residuals(theta_from_p(p), runs, points, n_axial=n_axial)
    res = least_squares(fun, p0, method="trf", x_scale=[0.01, 1.0, 0.01, 1.0, 0.01],
                        bounds=([-20, 1, -20, 1, 1.0], [20, 500, 20, 500, 3.0]),
                        ftol=1e-14, xtol=1e-14, gtol=1e-14, diff_step=1e-7, max_nfev=400,
                        verbose=verbose)
    return res
