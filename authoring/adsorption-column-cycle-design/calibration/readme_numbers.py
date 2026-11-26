"""Numbers quoted in the README (grid study, heel leakage, limit boundaries). Author-side."""
import json, os, sys, time
import numpy as np
from scipy.optimize import brentq
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tasks", "adsorption-column-cycle-design", "tests"))
import plant
E = json.load(open(os.path.join(HERE, "..", "..", "..", "tasks", "adsorption-column-cycle-design", "tests", "truth", "expected.json")))
c = E["constants"]; th = (c["q_max_mol_per_kg"], c["K_ref_m3_per_mol"], c["dH_ads_J_per_mol"], c["k_ldf_per_s"])
out = {}
T, cF, qr = plant.PLANT["T"], plant.PLANT["c_F"], plant.CYCLE["q_res"]
for name, TT in (("plant_T", T), ("lab_T", plant.LAB["T"])):
    K = float(plant.affinity(TT, th[1], th[2]))
    out[name] = {"K_m3_per_mol": K, "q_F_mol_per_kg": float(plant.q_eq(cF, TT, th)),
                 "heel_leak_fraction": qr / (K * (th[0] - qr)) / cF, "separation_factor_r": 1 / (1 + K * cF)}
grid = {}
for dz in (4e-3, 2e-3, 1e-3, 5e-4, 2.5e-4):
    t0 = time.time(); n = int(round(0.8 / dz))
    p = plant.plant_prediction(th, n_cells=n)
    L = E["best_design"]["bed_length_m"]
    d = plant.evaluate_design(th, L, plant.regeneration_time_h(L), n_cells=int(np.ceil(L / dz)))
    grid[f"{dz*1e3:.2f} mm"] = dict(p, y_peak_best=d["y_peak"], y_avg_best=d["y_avg"], seconds=time.time() - t0)
out["grid_study_central"] = grid
gp = lambda L: plant.evaluate_design(th, L, plant.regeneration_time_h(L))["y_peak"] - plant.CYCLE["y_peak_max"]
ga = lambda L: plant.evaluate_design(th, L, plant.regeneration_time_h(L))["y_avg"] - plant.CYCLE["y_avg_max"]
out["L_peak_limit_only"] = brentq(gp, 0.5, 0.8, xtol=1e-6)
out["L_avg_limit_only"] = brentq(ga, 0.5, 0.8, xtol=1e-6)
t0 = time.time(); plant.evaluate_design(th, 0.62, 3.9); out["verifier_design_sim_seconds"] = time.time() - t0
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(HERE, "readme_numbers.json"), "w"), indent=1)
