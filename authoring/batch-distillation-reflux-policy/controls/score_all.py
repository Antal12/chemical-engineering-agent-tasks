"""Score every calibration output with the real verifier image (tests/Dockerfile + test.sh).

Usage: python score_all.py <task package dir> <calibration dir> name [name ...]
Each <calibration dir>/outputs/<name>/ holds predictions.json and reflux_policy.json (an empty
or missing directory is the "no output" control). The verifier container runs without network,
with the outputs mounted read-only at /root/results. Results go to <calibration dir>/scores.json.
"""
import json
import os
import subprocess
import sys
import tempfile
import time

PKG, CAL = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
NAMES = sys.argv[3:]
IMAGE = "batch-distillation-reflux-policy-verifier-calib"

subprocess.run(["docker", "build", "-q", "-t", IMAGE, os.path.join(PKG, "tests")], check=True)
scores = {}
path = os.path.join(CAL, "scores.json")
if os.path.exists(path):
    scores = json.load(open(path))
for name in NAMES:
    out = os.path.join(CAL, "outputs", name)
    os.makedirs(out, exist_ok=True)
    with tempfile.TemporaryDirectory() as logs:
        t0 = time.time()
        p = subprocess.run(["docker", "run", "--rm", "--network", "none", "--cpus", "1",
                            "--memory", "1024m", "-v", f"{out}:/root/results:ro",
                            "-v", f"{logs}:/logs/verifier", IMAGE, "bash", "/tests/test.sh"],
                           capture_output=True, text=True)
        wall = time.time() - t0
        reward = open(os.path.join(logs, "reward.txt")).read().strip()
        failed = []
        ctrf = os.path.join(logs, "ctrf.json")
        if os.path.exists(ctrf):
            rep = json.load(open(ctrf))
            failed = [t["name"].split("::")[1] for t in rep["results"]["tests"]
                      if t["status"] == "failed"]
            msgs = {t["name"].split("::")[1]: (t.get("message") or "")[:300]
                    for t in rep["results"]["tests"] if t["status"] == "failed"}
        else:
            msgs = {}
    scores[name] = dict(reward=int(reward), exit=p.returncode, failed=failed, messages=msgs,
                        wall_s=round(wall, 1))
    print(f"{name:14s} reward {reward}  exit {p.returncode}  failed {failed}  ({wall:.1f} s)",
          flush=True)
with open(path, "w") as fh:
    json.dump(scores, fh, indent=2)
