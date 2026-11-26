"""Verifier hardening checks (author-side): malformed artifacts and exact-limit designs.

Builds one results folder per case from the oracle output and scores it with ../score_local.sh.
Usage: python hardening.py <python_for_scoring>
"""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ORACLE = os.path.join(HERE, "outputs", "oracle_local")
EXP = json.load(open(os.path.join(HERE, "..", "..", "..", "tasks", "adsorption-column-cycle-design",
                                  "tests", "truth", "expected.json")))
PRED = open(os.path.join(ORACLE, "predictions.json")).read()
L_BEST = EXP["best_design"]["bed_length_m"]


def design(L, t=None):
    return json.dumps({"bed_length_m": L, "adsorption_step_h": 2.0 + 3.0 * L if t is None else t})


CASES = {
    "no_output": (None, None, 0),
    "nan_constant": (PRED.replace(json.dumps(json.loads(PRED)["constants"]["k_ldf_per_s"]), "NaN"),
                     None, 0),
    "number_as_string": (PRED.replace('"t05_h": ', '"t05_h": "', 1).replace(',\n    "t50_h"', '",\n    "t50_h"', 1),
                         None, 0),
    "boolean_value": (None, '{"bed_length_m": true, "adsorption_step_h": 3.9}', 0),
    "extra_key": (None, '{"bed_length_m": 0.62, "adsorption_step_h": 3.9, "note": 1}', 0),
    "duplicate_key": (None, '{"bed_length_m": 0.62, "bed_length_m": 0.62, "adsorption_step_h": 3.9}', 0),
    "symlinked_predictions": ("SYMLINK", None, 0),
    "best_design_on_bound": (None, design(L_BEST), 1),
    "best_minus_1e-6_m": (None, design(L_BEST - 1e-6), 0),
    "step_one_ulp_short": (None, design(0.62, math.nextafter(2.0 + 3.0 * 0.62, 0.0)), 0),
    "step_longer_than_needed": (None, design(0.62, 3.90), 1),
    "step_much_too_long": (None, design(0.62, 4.40), 0),
    "bed_above_max": (None, design(1.21), 0),
}


def main(py):
    rows = []
    for name, (pred, des, want) in CASES.items():
        d = tempfile.mkdtemp()
        try:
            if pred == "SYMLINK":
                shutil.copy(os.path.join(ORACLE, "predictions.json"), os.path.join(d, "real.json"))
                os.symlink(os.path.join(d, "real.json"), os.path.join(d, "predictions.json"))
            elif name != "no_output":
                open(os.path.join(d, "predictions.json"), "w").write(pred if pred else PRED)
            if name != "no_output":
                src = des if des else open(os.path.join(ORACLE, "design.json")).read()
                open(os.path.join(d, "design.json"), "w").write(src)
            out = subprocess.run([os.path.join(HERE, "..", "score_local.sh"), d, py],
                                 capture_output=True, text=True).stdout
            got = out.strip().splitlines()[-1]
            reward = got.split("reward")[-1].strip()
            ok = reward == str(want)
            rows.append((name, want, reward, ok))
            print(f"{name:26s} want {want} got {reward:2s} {'OK' if ok else 'MISMATCH'}")
        finally:
            shutil.rmtree(d)
    json.dump([dict(case=n, want=w, got=g, ok=o) for n, w, g, o in rows],
              open(os.path.join(HERE, "hardening_log.json"), "w"), indent=2)
    assert all(r[3] for r in rows)


if __name__ == "__main__":
    main(sys.argv[1])
