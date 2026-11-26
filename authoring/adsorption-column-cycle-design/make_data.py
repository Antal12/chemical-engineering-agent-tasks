"""Generate the lab data for adsorption-column-cycle-design (author-side only).

The hidden generator constants below are NOT the scored truth. The scored truth is the minimiser
of the stated weighted-least-squares convention on the noisy data written here (make_truth.py).

Usage:  python make_data.py            (writes into ../../tasks/<slug>/environment/data)
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.join(HERE, "..", "..", "tasks", "adsorption-column-cycle-design")
sys.path.insert(0, os.path.join(TASK, "tests"))
import plant  # noqa: E402

# Hidden generator constants (q_max mol/kg, K_ref m3/mol at 298.15 K, dH_ads J/mol, k_ldf 1/s).
THETA_GEN = (3.52, 112.0, -43800.0, 4.4e-4)
SEED_ISO = 20261126
SEED_BT = 7311

ISO_T = [288.15, 298.15, 308.15]
ISO_C = [0.0025, 0.005, 0.010, 0.020, 0.040, 0.080, 0.150, 0.250]   # mol/m3
SIG_Y = 0.010                                                       # FID, fraction of feed
RUNS = [("B1", 0.10, 0.1, 11.0), ("B2", 0.25, 0.05, 4.8)]           # id, u_s, sample step h, end h


def main():
    out = os.path.join(TASK, "environment", "data")
    os.makedirs(out, exist_ok=True)

    # Gravimetric isotherm points: relative 1.5 % plus 0.008 mol/kg balance noise.
    rng = np.random.default_rng(SEED_ISO)
    rows = []
    for T in ISO_T:
        for c in ISO_C:
            q_true = float(plant.q_eq(c, T, THETA_GEN))
            q_obs = q_true + rng.normal(0.0, 0.008 + 0.015 * q_true)
            q_obs = round(q_obs, 4)
            sig = round(0.008 + 0.015 * q_obs, 4)
            rows.append((T, c, q_obs, sig))
    with open(os.path.join(out, "isotherms.csv"), "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["T_K", "c_mol_per_m3", "q_mol_per_kg", "sigma_q_mol_per_kg"])
        for T, c, q, s in rows:
            w.writerow([f"{T:.2f}", f"{c:.4f}", f"{q:.4f}", f"{s:.4f}"])

    # Breakthrough curves from the clean lab column, solved on a 0.25 mm grid.
    rng = np.random.default_rng(SEED_BT)
    brows = []
    for rid, u_s, dt_h, t_end_h in RUNS:
        n = int(round(t_end_h / dt_h))
        t_h = np.round(dt_h * np.arange(1, n + 1), 4)
        col = plant.ColumnRun(THETA_GEN, plant.LAB["L"], u_s, plant.LAB["T"], plant.LAB["c_F"],
                              0.0, float(t_h[-1] * 3600.0), n_cells=400)
        y_true = col.y_out(t_h * 3600.0)
        y_obs = np.round(y_true + rng.normal(0.0, SIG_Y, size=y_true.size), 4)
        for t, y in zip(t_h, y_obs):
            brows.append((rid, u_s, t, y, SIG_Y))
    with open(os.path.join(out, "breakthrough_lab.csv"), "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["run", "u_s_m_per_s", "t_h", "y_out", "sigma_y"])
        for rid, u_s, t, y, s in brows:
            w.writerow([rid, f"{u_s:.2f}", f"{t:.4f}", f"{y:.4f}", f"{s:.3f}"])

    setup = {
        "units": "SI unless stated; concentrations c in mol/m3 of gas, loadings q in mol/kg "
                 "adsorbent, times in h in the CSV files",
        "adsorbent_bed": {"voidage": plant.EPS, "bulk_density_kg_per_m3": plant.RHO_B,
                          "particle_diameter_m": plant.D_P},
        "lab_column": {"length_m": plant.LAB["L"], "inner_diameter_m": 0.030,
                       "temperature_K": plant.LAB["T"], "feed_concentration_mol_per_m3":
                       plant.LAB["c_F"], "initial_loading_mol_per_kg": 0.0,
                       "runs": {k: {"superficial_velocity_m_per_s": v}
                                for k, v in plant.LAB["u_s"].items()}},
        "plant": {"temperature_K": plant.PLANT["T"],
                  "superficial_velocity_m_per_s": plant.PLANT["u_s"],
                  "feed_concentration_mol_per_m3": plant.PLANT["c_F"],
                  "vessel_inner_diameter_m": 2.0},
        "prediction_column": {"length_m": plant.PREDICTION["L"],
                              "initial_loading_mol_per_kg": plant.PREDICTION["q0"],
                              "profile_time_h": plant.PREDICTION["t_profile_h"]},
        "cycle": {"residual_loading_mol_per_kg": plant.CYCLE["q_res"],
                  "regeneration_time_fixed_h": plant.CYCLE["t_reg_fixed_h"],
                  "regeneration_time_per_m_bed_h": plant.CYCLE["t_reg_per_m_h"],
                  "min_bed_length_m": plant.CYCLE["L_min"],
                  "max_bed_length_m": plant.CYCLE["L_max"],
                  "max_adsorption_step_h": 24.0,
                  "max_outlet_fraction": plant.CYCLE["y_peak_max"],
                  "max_time_average_outlet_fraction": plant.CYCLE["y_avg_max"]},
    }
    with open(os.path.join(out, "setup.json"), "w") as fh:
        json.dump(setup, fh, indent=2)
        fh.write("\n")
    print(f"wrote {len(rows)} isotherm points and {len(brows)} breakthrough samples to {out}")


if __name__ == "__main__":
    main()
