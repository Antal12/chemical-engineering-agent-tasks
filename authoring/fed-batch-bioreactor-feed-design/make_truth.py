"""Compute the scored truth with tests/plant.py (author side).

  python make_truth.py fit       -> tests/truth/constants.json (convention minimiser, two starts)
  python make_truth.py predict   -> validation-run predictions into tests/truth/expected.json
  python make_truth.py design    -> best-known design (from logs/design_search*.json) into expected.json
  python make_truth.py hashes    -> tests/truth/SHA256SUMS.txt
"""
import glob
import hashlib
import json
import math
import os
import sys

import numpy as np

from common import HERE, PKG, TRUTH, NAMES, fit, load_data, objective, plant
from design_tools import Evaluator, load_design_spec

START_A = [0.40, 20.0, 0.40, 0.20, 0.020]
START_B = [0.80, 100.0, 0.60, 0.50, 0.060]


def do_fit():
    runs, do = load_data()
    sols = []
    for x0 in (START_A, START_B):
        r = fit(x0, runs, do)
        sols.append({"start": x0, "x": [float(v) for v in r.x], "objective": float(2.0 * r.cost),
                     "status": int(r.status), "nfev": int(r.nfev)})
    xa, xb = np.array(sols[0]["x"]), np.array(sols[1]["x"])
    rel = float(np.max(np.abs(xa - xb) / np.abs(xa)))
    assert rel < 1e-5, f"starts disagree: {rel}"
    best = min(sols, key=lambda s: s["objective"])
    # local check: the objective rises in every coordinate direction
    J0 = objective(best["x"], runs, do)
    for i in range(len(NAMES)):
        for sgn in (-1, 1):
            x = np.array(best["x"]); x[i] *= 1 + sgn * 1e-4
            assert objective(x, runs, do) >= J0 - 1e-9
    out = {"identified": dict(zip(NAMES, best["x"])), "given": plant.GIVEN,
           "objective_chi2": J0, "n_residuals": int(sum(3 * len(r["t"]) for r in runs.values()) + len(do["t"])),
           "starts": sols, "max_relative_disagreement_between_starts": rel}
    os.makedirs(TRUTH, exist_ok=True)
    with open(os.path.join(TRUTH, "constants.json"), "w") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")
    print(json.dumps(out["identified"], indent=1), J0, rel)


def load_k():
    with open(os.path.join(TRUTH, "constants.json")) as fh:
        return plant.full_constants(json.load(fh)["identified"])


def validation_prediction(k):
    with open(os.path.join(PKG, "environment", "data", "validation_run.json")) as fh:
        v = json.load(fh)
    y0 = [v["X0_g_per_L"], v["S0_g_per_L"], v["P0_g_per_L"], v["C0_mg_per_L"], v["V0_L"]]
    segs = [(s["duration_h"], s["feed_L_per_h"]) for s in v["segments"]]
    r = plant.simulate_reactor(y0, segs, v["kLa_per_h"], v["S_F_g_per_L"], k)
    return {"X_final_g_per_L": r["X"], "S_final_g_per_L": r["S"], "P_final_g_per_L": r["P"],
            "V_final_L": r["V"], "DO_min_mg_per_L": r["DO_min"], "t_DO_min_h": r["t_DO_min"]}


def read_expected():
    p = os.path.join(TRUTH, "expected.json")
    if os.path.exists(p):
        with open(p) as fh:
            return json.load(fh)
    return {}


def write_expected(e):
    with open(os.path.join(TRUTH, "expected.json"), "w") as fh:
        json.dump(e, fh, indent=2)
        fh.write("\n")


def do_predict():
    e = read_expected()
    e["validation_run"] = validation_prediction(load_k())
    write_expected(e)
    print(json.dumps(e["validation_run"], indent=1))


def check_design(k, spec, segs):
    """Exact limits at rtol 1e-9, as in tests/test_outputs.py."""
    y0 = [spec["X0_g_per_L"], spec["S0_g_per_L"], spec["P0_g_per_L"], spec["C0_mg_per_L"], spec["V0_L"]]
    segs = [(float(d), float(F)) for d, F in segs if d > 0]
    fmt = (1 <= len(segs) <= spec["max_segments"]
           and abs(math.fsum(d for d, _ in segs) - spec["final_time_h"]) <= 1e-6
           and all(spec["feed_min_L_per_h"] <= F <= spec["feed_max_L_per_h"] for _, F in segs))
    if not fmt:
        return False, 0.0, None
    plant.RTOL = 1e-9
    r = plant.simulate_reactor(y0, segs, spec["kLa_max_per_h"], spec["S_F_g_per_L"], k)
    V = plant.fed_volume(spec["V0_L"], segs)
    ok = r["DO_min"] >= spec["DO_min_mg_per_L"] and V <= spec["V_max_L"] and r["S"] <= spec["S_final_max_g_per_L"]
    return ok, r["P"] * r["V"], r


def do_design():
    """Best-known design: best candidate of the searches, made exactly feasible at rtol 1e-9 by
    scaling all feed rates by (1 - eps) with the smallest eps in 1e-7..1e-4 that works."""
    k = load_k()
    spec = load_design_spec()
    best = None
    for f in sorted(glob.glob(os.path.join(HERE, "logs", "design_search*.json"))):
        with open(f) as fh:
            reps = json.load(fh)
        for rep in reps:
            segs = [(s["duration_h"], s["feed_L_per_h"]) for s in rep["segments"]]
            for eps in (0.0, 1e-7, 1e-6, 1e-5, 1e-4):
                ss = [(d, F * (1 - eps)) for d, F in segs]
                ok, PV, r = check_design(k, spec, ss)
                if r is None:
                    break
                if ok:
                    if best is None or PV > best[0]:
                        best = (PV, ss, os.path.basename(f), r, eps)
                    break
    PV, segs, src, r, eps = best
    e = read_expected()
    e["design"] = {"best_known_PV_g": PV,
                   "best_known_segments": [{"duration_h": d, "feed_L_per_h": F} for d, F in segs if d > 0],
                   "source": src, "feed_scale_eps": eps, "best_known_DO_min_mg_per_L": r["DO_min"],
                   "best_known_V_final_L": plant.fed_volume(spec["V0_L"], segs), "best_known_S_final_g_per_L": r["S"]}
    write_expected(e)
    print(json.dumps(e["design"], indent=1))


def do_hashes():
    files = ["truth/constants.json", "truth/expected.json", "truth/design_spec.json", "truth/validation_run.json",
             "plant.py", "test_outputs.py", "decide.py"]
    lines = []
    for f in files:
        with open(os.path.join(PKG, "tests", f), "rb") as fh:
            lines.append(f"{hashlib.sha256(fh.read()).hexdigest()}  {f}")
    with open(os.path.join(TRUTH, "SHA256SUMS.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    {"fit": do_fit, "predict": do_predict, "design": do_design, "hashes": do_hashes}[sys.argv[1]]()
