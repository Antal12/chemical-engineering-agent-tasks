"""Measured numbers behind each reward (for the README calibration table).

Usage: python measure.py <results_dir> [...]
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
os.environ.setdefault("RESULTS_DIR", "/nonexistent")
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "tasks", "fed-batch-bioreactor-feed-design", "tests")))
import test_outputs as T  # noqa: E402


def measure(d):
    T.PRED_PATH = os.path.join(d, "predictions.json")
    T.FEED_PATH = os.path.join(d, "feed_profile.json")
    out = {}
    try:
        c, v = T._predictions()
        out["const_rel_err"] = {k: c[k] / T.TRUTH_CONSTANTS["identified"][n] - 1 for k, n in T.CONST_KEYS.items()}
        ref = T.EXPECTED["validation_run"]
        out["val_err"] = {k: (v[k] / ref[k] - 1 if kind == "rel" else v[k] - ref[k]) for k, (kind, _) in T.VAL_TOL.items()}
    except AssertionError as e:
        out["predictions_error"] = str(e)
    try:
        segs = T._segments()
        r = T._simulate_design(segs)
        out["design"] = {"n_segments": len(segs), "DO_min": r["DO_min"], "t_DO_min": r["t_DO_min"],
                         "V_end": T.plant.fed_volume(T.SPEC["V0_L"], segs), "S_end": r["S"],
                         "PV": r["P"] * r["V"], "PV_over_best": r["P"] * r["V"] / T.EXPECTED["design"]["best_known_PV_g"]}
    except AssertionError as e:
        out["design_error"] = str(e)
    return out


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print("==", d)
        print(json.dumps(measure(d), indent=1))
