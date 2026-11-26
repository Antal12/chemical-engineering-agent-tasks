"""Calibration summary: errors of each output folder against the truth, and its design re-simulated
in tests/plant.py. Writes calibration_summary.json. Usage: python summarize.py"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.join(HERE, "..", "..", "..", "tasks", "adsorption-column-cycle-design", "tests")
sys.path.insert(0, TESTS)
import plant
E = json.load(open(os.path.join(TESTS, "truth", "expected.json")))
c = E["constants"]; th = (c["q_max_mol_per_kg"], c["K_ref_m3_per_mol"], c["dH_ads_J_per_mol"], c["k_ldf_per_s"])
rows = {}
for name in sorted(os.listdir(os.path.join(HERE, "outputs"))):
    d = os.path.join(HERE, "outputs", name)
    if not os.path.isdir(d):
        continue
    p = json.load(open(os.path.join(d, "predictions.json"))); g = json.load(open(os.path.join(d, "design.json")))
    r = {"const_rel_err": {k: p["constants"][k] / c[k] - 1 for k in c}}
    pp, ep = p["plant_prediction"], E["plant_prediction"]
    r["t05_rel_err"] = pp["t05_h"] / ep["t05_h"] - 1; r["t50_rel_err"] = pp["t50_h"] / ep["t50_h"] - 1
    r["z50_err_mm"] = 1e3 * (pp["z50_m"] - ep["z50_m"]); r["mtz_err_mm"] = 1e3 * (pp["mtz_width_m"] - ep["mtz_width_m"])
    L, t = g["bed_length_m"], g["adsorption_step_h"]
    ev = plant.evaluate_design(th, L, t)
    r["design"] = {"L": L, "t_A": t, "t_R": plant.regeneration_time_h(L), "y_peak": ev["y_peak"], "y_avg": ev["y_avg"],
                   "P_over_P_best": ev["productivity"] / E["best_design"]["productivity_m3_per_kg_h"]}
    rows[name] = r
    print(f"{name:30s} t05 {100*r['t05_rel_err']:+7.2f}% t50 {100*r['t50_rel_err']:+6.2f}% z50 {r['z50_err_mm']:+7.1f}mm "
          f"mtz {r['mtz_err_mm']:+7.1f}mm | L {L:.4f} tA {t:.3f} peak {ev['y_peak']:.4f} avg {ev['y_avg']:.5f} "
          f"P/Pb {r['design']['P_over_P_best']:.4f} | " + " ".join(f"{k.split('_')[0]} {100*v:+.2f}%" for k, v in r["const_rel_err"].items()))
L = 0.606558342739931
ev = plant.evaluate_design(th, L, plant.regeneration_time_h(L))
rows["_peak_limit_only_design"] = {"L": L, **ev}
print("peak-limit-only design", L, ev)
json.dump(rows, open(os.path.join(HERE, "calibration_summary.json"), "w"), indent=1)
