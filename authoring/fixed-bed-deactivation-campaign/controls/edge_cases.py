#!/usr/bin/env python3
"""Adversarial / malformed artifacts derived from the reference output, to confirm the checks
reject them (each must score 0) and accept values exactly on a bound (bound_exact must score 1).

Usage: python edge_cases.py <oracle_out_dir> <out_root>
"""
import json
import math
import os
import shutil
import sys
from pathlib import Path

src, root = Path(sys.argv[1]), Path(sys.argv[2])
pred = json.loads((src / "predictions.json").read_text())
prog = json.loads((src / "temperature_program.json").read_text())


def make(name, p=None, g=None, raw_pred=None, raw_prog=None):
    d = root / name
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / "predictions.json").write_text(raw_pred if raw_pred is not None else json.dumps(p if p is not None else pred))
    (d / "temperature_program.json").write_text(raw_prog if raw_prog is not None else json.dumps(g if g is not None else prog))
    return d


def copy():
    return json.loads(json.dumps(pred)), json.loads(json.dumps(prog))

# symbolic link to a truth file inside the checking container
d = make("symlink_pred")
os.remove(d / "predictions.json")
os.symlink("/tests/truth/expected.json", d / "predictions.json")
# NaN, boolean, string, extra key, duplicate key
make("nan_value", raw_pred=json.dumps(pred).replace(str(pred["activity_at_300_day"]["inlet"]), "NaN"))
p, g = copy(); p["constants"]["d"] = True; make("bool_number", p=p)
p, g = copy(); p["exit_conversion"]["t_0_day"] = str(p["exit_conversion"]["t_0_day"]); make("string_number", p=p)
p, g = copy(); p["extra"] = 1; make("extra_key", p=p)
make("duplicate_key", raw_prog='{"time_day": %s, "time_day": %s, "temperature_K": %s}'
     % (json.dumps(prog["time_day"]), json.dumps(prog["time_day"]), json.dumps(prog["temperature_K"])))
# program structure
p, g = copy(); g["time_day"].insert(1, g["time_day"][1] / 2); g["temperature_K"].insert(1, (g["temperature_K"][0] + g["temperature_K"][1]) / 2); make("five_points", g=g)
p, g = copy(); g["time_day"][0] = 1e-9; make("start_not_zero", g=g)
# a temperature one double above T_max
p, g = copy(); g["temperature_K"][-1] = math.nextafter(700.0, 800.0); make("above_tmax_1ulp", g=g)
# a ramp one double steeper than allowed on the last segment
p, g = copy(); t, T = g["time_day"], g["temperature_K"]
T[-1] = T[-2] + 0.3 * (t[-1] - t[-2])
while abs(T[-1] - T[-2]) <= 0.3 * (t[-1] - t[-2]):
    T[-1] = math.nextafter(T[-1], 1e9)
make("ramp_1ulp_too_steep", g=g)
# conversion target missed: extend the run by 2 days (T capped at T_max, ramp still allowed)
p, g = copy(); t, T = g["time_day"], g["temperature_K"]
s = (T[-1] - T[-2]) / (t[-1] - t[-2]); t[-1] += 2.0; T[-1] = min(700.0, T[-2] + s * (t[-1] - t[-2]))
make("run_extended_2_day", g=g)
# values exactly on the bounds must be accepted: last point exactly at T_max and the last ramp
# exactly on the limit in double precision (|dT| == 0.3 * dt)
p, g = copy(); t, T = g["time_day"], g["temperature_K"]
T[3] = 700.0
c = t[2]
for _ in range(4000):                     # moves t2 and T2 by about 1e-10 at most
    T2 = 700.0 - 0.3 * (t[3] - c)
    if abs(T[3] - T2) == 0.3 * (t[3] - c):
        t[2], T[2] = c, T2
        break
    c = math.nextafter(c, -1e9)
assert abs(T[3] - T[2]) == 0.3 * (t[3] - t[2]) and T[3] == 700.0
make("bound_exact", g=g)
print("written to", root)
