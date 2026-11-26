"""Generate the lab data of the task (author side only, never shipped to the agent).

The generator constants below are the "plant truth" used only to make noisy data. The scored
constants are NOT these values: they are the minimiser of the stated weighted-least-squares
convention on the generated data (see make_truth.py).

Usage: python make_data.py   (writes ../../tasks/fed-batch-bioreactor-feed-design/environment/data/
       and copies validation_run.json and design_spec.json into tests/truth/)
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "..", "..", "tasks", "fed-batch-bioreactor-feed-design")
sys.path.insert(0, os.path.join(PKG, "tests"))
import plant  # noqa: E402

GENERATOR = {"mu_max": 0.58, "K_i": 42.0, "Y_xs": 0.47, "alpha": 0.30, "beta": 0.040}
SEED = 20261126

# DO-controlled small batch reactors (oxygen-enriched sparging, DO held at 2.80 mg/L).
C_HELD = 2.80
X0_BATCH = 0.15
BATCH_RUNS = [("B1", 5.0, 10), ("B2", 15.0, 12), ("B3", 40.0, 16), ("B4", 80.0, 22), ("B5", 130.0, 24)]

# Stirred tank, air, no feed, fixed kLa: dissolved-oxygen trace.
DO_RUN = {"kLa_per_h": 200.0, "X0_g_per_L": 0.30, "S0_g_per_L": 5.5, "P0_g_per_L": 0.0,
          "C0_mg_per_L": 7.00, "V_L": 1.50, "t_first_h": 1.50, "t_last_h": 5.50, "dt_h": 0.05,
          "sigma_C_mg_per_L": 0.05}


# Validation run and design problem (written verbatim to environment/data/ and tests/truth/).
VALIDATION_RUN_JSON = """{
  "description": "Fed-batch run in the stirred tank with air sparging at a fixed kLa. Feed sugar concentration S_F. Feed is piecewise constant; segments run back to back from t = 0.",
  "kLa_per_h": 250.0,
  "S_F_g_per_L": 500.0,
  "X0_g_per_L": 0.25,
  "S0_g_per_L": 8.0,
  "P0_g_per_L": 0.0,
  "C0_mg_per_L": 7.0,
  "V0_L": 1.5,
  "segments": [
    {"duration_h": 6.0, "feed_L_per_h": 0.0},
    {"duration_h": 6.0, "feed_L_per_h": 0.006},
    {"duration_h": 6.0, "feed_L_per_h": 0.009},
    {"duration_h": 6.0, "feed_L_per_h": 0.011}
  ],
  "final_time_h": 24.0
}
"""

DESIGN_SPEC_JSON = """{
  "description": "Production fed-batch to be designed. Same stirred tank, air sparging, agitation and aeration at their maximum (kLa = kLa_max for the whole run).",
  "kLa_max_per_h": 360.0,
  "S_F_g_per_L": 500.0,
  "X0_g_per_L": 0.25,
  "S0_g_per_L": 8.0,
  "P0_g_per_L": 0.0,
  "C0_mg_per_L": 7.0,
  "V0_L": 1.5,
  "final_time_h": 30.0,
  "max_segments": 6,
  "feed_min_L_per_h": 0.0,
  "feed_max_L_per_h": 0.040,
  "V_max_L": 2.0,
  "DO_min_mg_per_L": 1.40,
  "S_final_max_g_per_L": 0.50
}
"""


def sig_x(x):
    return 0.03 + 0.03 * max(x, 0.0)


def sig_s(s):
    return 0.05 + 0.02 * max(s, 0.0)


def sig_p(p):
    return 0.02 + 0.02 * max(p, 0.0)


def main():
    out = os.path.join(PKG, "environment", "data")
    os.makedirs(out, exist_ok=True)
    k = plant.full_constants(GENERATOR)
    rng = np.random.default_rng(SEED)

    rows = []
    cond = {}
    for run, S0, tend in BATCH_RUNS:
        tt = np.arange(0.0, tend + 1e-9, 1.0)
        Y = plant.simulate_dostat_batch(X0_BATCH, S0, 0.0, C_HELD, tt, k)
        cond[run] = {"X0_g_per_L": X0_BATCH, "S0_g_per_L": S0, "P0_g_per_L": 0.0,
                     "C_held_mg_per_L": C_HELD, "last_sample_h": float(tend)}
        for i in range(1, len(tt)):
            x, s, p = Y[0, i], max(Y[1, i], 0.0), Y[2, i]
            xm = round(max(x + rng.normal(0.0, 0.03 + 0.03 * x), 0.0), 3)
            sm = round(max(s + rng.normal(0.0, 0.05 + 0.02 * s), 0.0), 3)
            pm = round(max(p + rng.normal(0.0, 0.02 + 0.02 * p), 0.0), 3)
            rows.append([run, f"{tt[i]:.2f}", f"{xm:.3f}", f"{sm:.3f}", f"{pm:.3f}",
                         f"{sig_x(xm):.4f}", f"{sig_s(sm):.4f}", f"{sig_p(pm):.4f}"])
    with open(os.path.join(out, "batch_runs.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "t_h", "X_g_per_L", "S_g_per_L", "P_g_per_L",
                    "sigma_X_g_per_L", "sigma_S_g_per_L", "sigma_P_g_per_L"])
        w.writerows(rows)
    with open(os.path.join(out, "batch_conditions.json"), "w") as fh:
        json.dump(cond, fh, indent=2)
        fh.write("\n")

    d = DO_RUN
    td = np.round(np.arange(d["t_first_h"], d["t_last_h"] + 1e-9, d["dt_h"]), 4)
    y0 = [d["X0_g_per_L"], d["S0_g_per_L"], d["P0_g_per_L"], d["C0_mg_per_L"], d["V_L"]]
    r = plant.simulate_reactor(y0, [(d["t_last_h"], 0.0)], d["kLa_per_h"], 0.0, k)
    C = plant.reactor_states_at(y0, [(d["t_last_h"], 0.0)], d["kLa_per_h"], 0.0, k, td)[3]
    Cm = np.round(C + rng.normal(0.0, d["sigma_C_mg_per_L"], td.size), 3)
    with open(os.path.join(out, "do_trace.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t_h", "C_mg_per_L"])
        for a, b in zip(td, Cm):
            w.writerow([f"{a:.2f}", f"{b:.3f}"])
    cond_do = {key: d[key] for key in ("kLa_per_h", "X0_g_per_L", "S0_g_per_L", "P0_g_per_L",
                                       "C0_mg_per_L", "V_L", "sigma_C_mg_per_L")}
    cond_do["feed"] = "none"
    with open(os.path.join(out, "do_trace_conditions.json"), "w") as fh:
        json.dump(cond_do, fh, indent=2)
        fh.write("\n")
    for name, text in (("validation_run.json", VALIDATION_RUN_JSON), ("design_spec.json", DESIGN_SPEC_JSON)):
        for folder in (out, os.path.join(PKG, "tests", "truth")):
            with open(os.path.join(folder, name), "w") as fh:
                fh.write(text)
    print("batch rows", len(rows), "DO points", td.size, "DO run min", r["DO_min"], "at", r["t_DO_min"])


if __name__ == "__main__":
    main()
