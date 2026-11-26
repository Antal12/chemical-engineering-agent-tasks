"""Checks for the fixed-bed deactivation campaign task.

Reads the two artifacts in /root/results/ (symlink-safe, strict JSON), compares the identified
constants and the predictions with tests/truth/expected.json, and re-simulates the submitted
temperature program in tests/plant.py at the convention constants (tests/truth/constants.json),
checking every limit exactly and the conversion continuously over the whole run.
"""
import json
import math
import os
import stat
from pathlib import Path

import plant

HERE = Path(__file__).resolve().parent
RESULTS = Path("/root/results")
PREDICTIONS = RESULTS / "predictions.json"
PROGRAM = RESULTS / "temperature_program.json"

with open(HERE / "truth" / "expected.json", encoding="utf-8") as _fh:
    EXPECTED = json.load(_fh)
with open(HERE / "truth" / "constants.json", encoding="utf-8") as _fh:
    CONSTANTS = json.load(_fh)["convention_constants"]
with open(HERE / "truth" / "design.json", encoding="utf-8") as _fh:
    DESIGN = json.load(_fh)

CONST_KEYS = ["k_ref_m3_per_kg_s", "E_J_per_mol", "kd_ref_per_day", "Ed_J_per_mol", "d"]
X_KEYS = ["t_0_day", "t_90_day", "t_180_day", "t_270_day", "t_300_day"]
A_KEYS = ["inlet", "middle", "outlet"]

# Industrial bed of the instruction (a copy of environment/data/industrial_bed.json).
_b, _f = DESIGN["industrial_bed"]["bed"], DESIGN["industrial_bed"]["feed"]
BED = plant.Bed.from_geometry(_b["length_m"], _b["diameter_m"], _b["bulk_density_kg_m3"],
                              _f["total_molar_flow_mol_s"], _f["pressure_bar"] * 1e5, _f["y_A"])
LIM = DESIGN["limits"]


# ---------------------------------------------------------------------------------------------
# strict, symlink-safe artifact reading
# ---------------------------------------------------------------------------------------------
def _read_artifact(path):
    """Bytes of an artifact that must be a regular file: lstat rejects a symbolic link, the file
    is opened with O_NOFOLLOW and fstat must again show a regular file."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        raise AssertionError(f"missing {path}")
    assert not stat.S_ISLNK(st.st_mode), f"{path} is a symbolic link"
    assert stat.S_ISREG(st.st_mode), f"{path} is not a regular file"
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as e:
        raise AssertionError(f"{path} cannot be opened as a regular file: {e}")
    with os.fdopen(fd, "rb") as fh:
        assert stat.S_ISREG(os.fstat(fh.fileno()).st_mode), f"{path} is not a regular file"
        data = fh.read(1_000_000)
    return data


def _no_constants(name):
    raise AssertionError(f"non-finite number {name} is not allowed")


def _no_duplicates(pairs):
    keys = [k for k, _ in pairs]
    assert len(keys) == len(set(keys)), f"duplicate keys in {keys}"
    return dict(pairs)


def _load_json(path):
    raw = _read_artifact(path)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise AssertionError(f"{path} is not UTF-8: {e}")
    try:
        return json.loads(text, parse_constant=_no_constants, object_pairs_hook=_no_duplicates)
    except json.JSONDecodeError as e:
        raise AssertionError(f"{path} is not valid JSON: {e}")


def _number(v, where):
    assert isinstance(v, (int, float)) and not isinstance(v, bool), \
        f"{where} must be a JSON number, got {type(v).__name__}"
    v = float(v)
    assert math.isfinite(v), f"{where} must be finite"
    return v


def _object(obj, keys, where):
    assert isinstance(obj, dict), f"{where} must be a JSON object"
    assert sorted(obj) == sorted(keys), f"{where} must have exactly the keys {keys}, got {sorted(obj)}"
    return {k: _number(obj[k], f"{where}.{k}") for k in keys}


def _predictions():
    doc = _load_json(PREDICTIONS)
    assert isinstance(doc, dict), "predictions.json must be a JSON object"
    top = ["constants", "exit_conversion", "activity_at_300_day"]
    assert sorted(doc) == sorted(top), f"predictions.json must have exactly the keys {top}"
    return (_object(doc["constants"], CONST_KEYS, "constants"),
            _object(doc["exit_conversion"], X_KEYS, "exit_conversion"),
            _object(doc["activity_at_300_day"], A_KEYS, "activity_at_300_day"))


def _program():
    """The submitted program as two lists, after the structural requirements: 2 to 4 points,
    t0 = 0 exactly, strictly increasing times, end time at most the stated maximum."""
    doc = _load_json(PROGRAM)
    assert isinstance(doc, dict) and sorted(doc) == ["temperature_K", "time_day"], \
        "temperature_program.json must have exactly the keys time_day and temperature_K"
    t, T = doc["time_day"], doc["temperature_K"]
    assert isinstance(t, list) and isinstance(T, list), "time_day and temperature_K must be arrays"
    assert len(t) == len(T), "time_day and temperature_K must have the same length"
    assert 2 <= len(t) <= LIM["max_points"], f"the program must have 2 to {LIM['max_points']} points"
    t = [_number(v, f"time_day[{i}]") for i, v in enumerate(t)]
    T = [_number(v, f"temperature_K[{i}]") for i, v in enumerate(T)]
    assert t[0] == 0.0, "the program must start at time_day = 0"
    assert all(t[i + 1] > t[i] for i in range(len(t) - 1)), "time_day must increase strictly"
    assert t[-1] <= LIM["max_end_time_day"], f"the end time must be at most {LIM['max_end_time_day']} days"
    return t, T


# ---------------------------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------------------------
def test_identified_constants():
    """The five constants must match the minimiser of the stated weighted-least-squares
    convention: k_ref within 0.05 % and kd_ref within 0.9 % (relative), E within 70 J/mol, Ed
    within 900 J/mol and d within 0.05 (absolute). Basis: half of the one-standard-error
    uncertainty that the stated lab-data noise puts on each constant, rounded down; correct
    implementations agree with each other to better than 1e-5 relative."""
    const, _, _ = _predictions()
    tol = EXPECTED["tolerances"]["constants"]
    bad = []
    for k in CONST_KEYS:
        ref = CONSTANTS[k]
        if "rel" in tol[k]:
            ok = abs(const[k] - ref) <= tol[k]["rel"] * abs(ref)
        else:
            ok = abs(const[k] - ref) <= tol[k]["abs"]
        if not ok:
            bad.append(f"{k}: {const[k]!r} vs {ref!r} (tolerance {tol[k]})")
    assert not bad, "constants outside tolerance: " + "; ".join(bad)


def test_predicted_exit_conversion():
    """Exit conversion of the industrial bed under the stated operating plan at days 0, 90, 180,
    270 and 300 must be within 0.001, 0.001, 0.002, 0.006 and 0.01 (absolute) of the model at the
    convention constants. Basis: half of the propagated one-standard-error noise uncertainty of
    each prediction, rounded down, but never below 0.001 (over 100x the numerical spread between
    correct methods)."""
    _, X, _ = _predictions()
    tol = EXPECTED["tolerances"]["exit_conversion_abs"]
    bad = [f"{k}: {X[k]!r} vs {EXPECTED['exit_conversion'][k]!r} (tolerance {tol[k]})"
           for k in X_KEYS if not abs(X[k] - EXPECTED["exit_conversion"][k]) <= tol[k]]
    assert not bad, "exit conversion outside tolerance: " + "; ".join(bad)


def test_predicted_activity_profile():
    """Catalyst activity at the bed inlet (z = 0), middle (z = L/2) and outlet (z = L) at the end
    of the operating plan (day 300) must be within 0.009, 0.01 and 0.01 (absolute) of the model at
    the convention constants. Basis: half of the propagated one-standard-error noise uncertainty,
    rounded down. A model that misplaces the deactivation front misses these by 0.1 or more."""
    _, _, a = _predictions()
    tol = EXPECTED["tolerances"]["activity_abs"]
    bad = [f"{k}: {a[k]!r} vs {EXPECTED['activity_at_300_day'][k]!r} (tolerance {tol[k]})"
           for k in A_KEYS if not abs(a[k] - EXPECTED["activity_at_300_day"][k]) <= tol[k]]
    assert not bad, "activity outside tolerance: " + "; ".join(bad)


def test_program_limits():
    """The temperature program must have 2 to 4 points starting at day 0 with strictly increasing
    times, every point within T_min = 630 K and T_max = 700 K, and every segment within the ramp
    limit |T[i+1] - T[i]| <= 0.30 * (t[i+1] - t[i]) evaluated in double precision. Exact limits:
    a value on a bound is allowed, one past it is not."""
    t, T = _program()
    for i, v in enumerate(T):
        assert LIM["T_min_K"] <= v <= LIM["T_max_K"], f"temperature_K[{i}] = {v!r} outside limits"
    r = LIM["max_ramp_K_per_day"]
    for i in range(len(t) - 1):
        assert abs(T[i + 1] - T[i]) <= r * (t[i + 1] - t[i]), \
            f"segment {i} ramps faster than {r} K/day"


def test_program_conversion_and_run_length():
    """Re-simulated in the plant model at the convention constants, the program must keep the exit
    conversion at or above 0.92 at every instant from day 0 to its end time (samples at most 0.05
    day apart plus Brent refinement of the deepest local minima; plant numerical error below 1e-9),
    and its end time (the run length) must be at least 99.0 % of the best-known run length of the
    stated design problem. Basis: two independent correct design methods reach 0.05 % and 0.11 %
    below the best-known value with conversion margins of 1e-4 and 2e-4; a margin of 0.001 costs
    0.5 % and one of 0.002 about 1.0 %; the best 3-point program is 1.4 % short."""
    t, T = _program()
    run = plant.ProgramRun(t, T, tuple(CONSTANTS[k] for k in CONST_KEYS), BED)
    x_min, t_at = run.min_conversion()
    assert x_min >= LIM["X_target"], \
        f"exit conversion falls to {x_min:.6f} < {LIM['X_target']} at day {t_at:.3f}"
    need = DESIGN["required_run_length_day"]
    assert t[-1] >= need, f"run length {t[-1]:.3f} days is below the required {need:.3f} days"
