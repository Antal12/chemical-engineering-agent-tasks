"""Score a results directory with the task's own checks (tests/test_outputs.py + tests/decide.py).

Usage: python score_local.py <results_dir> [<results_dir> ...]
Prints the reward and the failing checks with their messages for each directory.
"""
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.normpath(os.path.join(HERE, "..", "..", "tasks", "fed-batch-bioreactor-feed-design", "tests"))
sys.dont_write_bytecode = True
sys.path.insert(0, TESTS)
import decide  # noqa: E402


def score(results):
    with tempfile.TemporaryDirectory() as tmp:
        ctrf = os.path.join(tmp, "ctrf.json")
        env = dict(os.environ, RESULTS_DIR=os.path.abspath(results), PYTHONDONTWRITEBYTECODE="1")
        t = time.time()
        p = subprocess.run([sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "--ctrf", ctrf,
                            os.path.join(TESTS, "test_outputs.py"), "-q"], cwd=TESTS, env=env,
                           capture_output=True, text=True)
        secs = time.time() - t
        with open(ctrf) as fh:
            rep = json.load(fh)
    reward = decide.decide(p.returncode, rep)
    fails = {t["name"].split("::")[1]: (t.get("message") or "")[:400] for t in rep["results"]["tests"]
             if t["status"] == "failed"}
    return reward, fails, secs


if __name__ == "__main__":
    for d in sys.argv[1:]:
        r, f, s = score(d)
        print(f"== {d}: reward {r} ({s:.1f} s)")
        for name, msg in f.items():
            print(f"   FAIL {name}: {msg}")
