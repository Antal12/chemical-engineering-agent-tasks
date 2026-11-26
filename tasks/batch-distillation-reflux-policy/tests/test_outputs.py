"""Requirement checks for the batch rectifier task.

Artifacts (copied from the agent container):
  /root/results/predictions.json   identified constants and constant-reflux predictions
  /root/results/reflux_policy.json piecewise-constant reflux policy for the product cut

Reference values live in truth/ (convention minimiser and its predictions, computed by the
author with plant.py). The reflux policy is re-simulated here in plant.py at the convention
constants, so feasibility is judged by the stated model, not by the agent's own numbers.
"""
import json
import math
import os
import stat
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plant  # noqa: E402

RESULTS = "/root/results"
PRED_PATH = os.path.join(RESULTS, "predictions.json")
POLICY_PATH = os.path.join(RESULTS, "reflux_policy.json")

with open(os.path.join(HERE, "truth", "expected.json"), encoding="utf-8") as _fh:
    EXP = json.load(_fh)
with open(os.path.join(HERE, "truth", "constants.json"), encoding="utf-8") as _fh:
    CONST = json.load(_fh)
THETA = (CONST["A12"], CONST["A21"], CONST["E_MV"])

PRED_KEYS = ["A12", "A21", "E_MV", "xD_at_Dc_0", "xD_at_Dc_6", "xD_at_Dc_12", "xD_at_Dc_18",
             "xD_at_Dc_24", "xS_end", "xD_average", "t_xD_090_h"]
SEG_KEYS = ["end_time_h", "reflux_ratio"]


# ----------------------------------------------------------------------------- strict reading
MAX_BYTES = 1 << 20      # an artifact larger than 1 MB is not a plausible answer


def _read_artifact(path):
    """Bytes of an artifact, accepted only as a regular file. The path is inspected with lstat
    (a symbolic link or special file is refused, never followed), opened with O_NOFOLLOW, and
    the open descriptor must be the same regular file (device and inode) that lstat saw."""
    try:
        seen = os.lstat(path)
    except FileNotFoundError:
        raise AssertionError(f"{path} was not written")
    if stat.S_ISLNK(seen.st_mode) or not stat.S_ISREG(seen.st_mode):
        raise AssertionError(f"{path} must be a regular file, not a link or a special file")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
    except OSError as exc:
        raise AssertionError(f"{path} could not be opened without following links ({exc})")
    try:
        held = os.fstat(fd)
        if not stat.S_ISREG(held.st_mode) or \
                (held.st_dev, held.st_ino) != (seen.st_dev, seen.st_ino):
            raise AssertionError(f"{path} was replaced while it was being read")
        data = b""
        while len(data) <= MAX_BYTES:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            data += chunk
        if len(data) > MAX_BYTES:
            raise AssertionError(f"{path} is larger than {MAX_BYTES} bytes")
        return data
    finally:
        os.close(fd)


def _no_duplicates(pairs):
    keys = [k for k, _ in pairs]
    assert len(keys) == len(set(keys)), f"duplicate keys in {keys}"
    return dict(pairs)


def _reject_constant(name):
    raise AssertionError(f"non-finite number {name} is not allowed")


def _strict_json(path):
    raw = _read_artifact(path)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise AssertionError(f"{path} is not UTF-8")
    try:
        return json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise AssertionError(f"{path} is not valid JSON: {exc}")


def _number(value, what):
    """A JSON number (int or float, never a boolean or a string) that is finite."""
    assert isinstance(value, (int, float)) and not isinstance(value, bool), \
        f"{what} must be a JSON number, got {type(value).__name__}"
    value = float(value)
    assert math.isfinite(value), f"{what} must be finite"
    return value


def load_predictions():
    obj = _strict_json(PRED_PATH)
    assert isinstance(obj, dict), "predictions.json must hold one JSON object"
    assert sorted(obj) == sorted(PRED_KEYS), \
        f"predictions.json keys {sorted(obj)} differ from {sorted(PRED_KEYS)}"
    return {k: _number(obj[k], k) for k in PRED_KEYS}


def load_policy():
    obj = _strict_json(POLICY_PATH)
    assert isinstance(obj, dict) and sorted(obj) == ["segments"], \
        "reflux_policy.json must be an object with the single key 'segments'"
    segs = obj["segments"]
    nmax = EXP["design"]["max_segments"]
    assert isinstance(segs, list) and 1 <= len(segs) <= nmax, \
        f"'segments' must be a list of 1 to {nmax} entries"
    out = []
    for i, s in enumerate(segs):
        assert isinstance(s, dict) and sorted(s) == SEG_KEYS, \
            f"segment {i} must have exactly the keys {SEG_KEYS}"
        out.append((_number(s["reflux_ratio"], f"segment {i} reflux_ratio"),
                    _number(s["end_time_h"], f"segment {i} end_time_h")))
    return out


def _check(name, got, ref, tol):
    err = abs(got - ref)
    assert err <= tol, f"{name} = {got:.6g}, reference {ref:.6g}, |error| {err:.3g} > {tol:.3g}"


# ----------------------------------------------------------------------------- checks
def test_identified_constants():
    """A12, A21 and E_MV must match the minimiser of the stated weighted least-squares
    convention within the stated absolute tolerances 0.004, 0.012 and 0.006. Basis: 0.6 to 0.7
    of each constant's standard error (0.0058, 0.0205, 0.0090) from the convention's Jacobian;
    two independent implementations of the convention agree to about 1e-7, and a sequential
    fit (VLE first, then the pilot run) stays within 0.2 of each tolerance. Models with an
    ideal liquid, a constant relative volatility or ideal trays end up with an efficiency that
    is off by 0.078 or more."""
    p = load_predictions()
    tol = EXP["tolerances"]
    for k in ("A12", "A21", "E_MV"):
        _check(k, p[k], CONST[k], tol[k])


def test_distillate_profile_prediction():
    """Instantaneous distillate mole fraction of A in the stated constant-reflux batch at
    Dc = 0, 6, 12, 18 and 24 kmol, each within 0.0015 of the reference. Basis: standard
    deviations propagated from the data noise are 0.0011 to 0.0019; two independent correct
    methods agree to better than 1e-6; the ideal-liquid, constant-volatility and ideal-tray
    models miss by 0.040 to 0.17 at their worst point (26 to 110 times the tolerance)."""
    p = load_predictions()
    ref = EXP["prediction"]
    tol = EXP["tolerances"]["xD"]
    for d in (0, 6, 12, 18, 24):
        key = f"xD_at_Dc_{d}"
        _check(key, p[key], ref[key], tol)


def test_end_state_and_timing_prediction():
    """Still composition at Dc = 24 kmol (within 0.0008), average distillate composition over
    the run (within 0.0015) and the time at which the instantaneous distillate mole fraction
    first falls to 0.90 (within 0.025 h). Basis: noise-propagated standard deviations 0.0006,
    0.0014 and 0.018 h; two independent correct methods agree to better than 1e-5; the wrong
    VLE and ideal-tray models miss the crossing time by 0.086 to 0.97 h."""
    p = load_predictions()
    ref = EXP["prediction"]
    tol = EXP["tolerances"]
    _check("xS_end", p["xS_end"], ref["xS_end"], tol["xS_end"])
    _check("xD_average", p["xD_average"], ref["xD_average"], tol["xD_average"])
    _check("t_xD_090_h", p["t_xD_090_h"], ref["t_xD_090_h"], tol["t_xD_090_h"])


def _policy_segments(policy):
    """(R, duration) list after checking reflux bounds and segment timing exactly."""
    d = EXP["design"]
    segs, t_prev = [], 0.0
    for i, (R, t_end) in enumerate(policy):
        assert d["R_min"] <= R <= d["R_max"], \
            f"segment {i}: reflux ratio {R!r} outside [{d['R_min']}, {d['R_max']}]"
        dur = t_end - t_prev
        assert dur >= d["min_segment_h"], \
            f"segment {i}: duration {dur!r} h is shorter than {d['min_segment_h']} h"
        segs.append((R, dur))
        t_prev = t_end
    return segs


def test_reflux_policy_meets_limits_in_plant():
    """Re-simulate the policy in plant.py at the convention constants (charge 100 kmol at
    xA = 0.45, boil-up 40 kmol/h). Every limit is checked exactly as stated, a value on its
    bound is accepted: 1 to 4 segments, 1.0 <= R <= 30.0, every segment at least 0.25 h,
    still holdup at the stop >= 20 kmol, average distillate mole fraction of A >= 0.95 and
    recovery of A >= 0.92."""
    d = EXP["design"]
    segs = _policy_segments(load_policy())
    try:
        res = plant.run_batch(d["S0"], d["x0"], d["V"], segs, THETA)
    except ValueError as exc:
        raise AssertionError(f"policy cannot be run: {exc}")
    assert res["S"] >= d["S_min"], f"still holdup {res['S']:.6f} kmol below {d['S_min']} kmol"
    assert res["avg_xD"] >= d["purity_min"], \
        f"average distillate purity {res['avg_xD']:.8f} below {d['purity_min']}"
    assert res["recovery"] >= d["recovery_min"], \
        f"recovery of A {res['recovery']:.8f} below {d['recovery_min']}"


def test_reflux_policy_batch_time_within_gap():
    """The batch time (end_time_h of the last segment) must not exceed the best-known minimum
    batch time for at most four segments (truth/expected.json) by more than 3 %. Basis: the
    best single constant reflux ratio needs 14.4 % more time; the 2-, 3- and 4-segment optima
    are 1.9 %, 0.5 % and 0 % above it, and two independent correct methods land within 0.1 %
    of it with their safety margins."""
    d = EXP["design"]
    policy = load_policy()
    _policy_segments(policy)
    t_stop = policy[-1][1]
    limit = d["t_best_h"] * (1.0 + d["time_gap"])
    assert t_stop <= limit, \
        f"batch time {t_stop:.5f} h exceeds {limit:.5f} h (best-known {d['t_best_h']:.5f} h + 3 %)"
