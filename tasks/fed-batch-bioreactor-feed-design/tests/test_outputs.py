"""Checks of the fed-batch bioreactor task outputs.

Artifacts (uploaded from the agent container):
  /root/results/predictions.json   identified constants + validation-run predictions
  /root/results/feed_profile.json  production feed profile (piecewise constant, <= 6 segments)

Truth (verifier only): truth/constants.json holds the minimiser of the stated weighted-least-squares
convention (computed author-side with plant.py, two starts agree to < 1e-6 relative);
truth/expected.json holds the validation-run predictions at those constants and the best-known
product P*V of the design problem.
"""
import json
import math
import os
import stat
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plant  # noqa: E402

RESULTS = os.environ.get("RESULTS_DIR", "/root/results")
PRED_PATH = os.path.join(RESULTS, "predictions.json")
FEED_PATH = os.path.join(RESULTS, "feed_profile.json")

# Stated in instruction.md.
CONST_KEYS = {"mu_max_per_h": "mu_max", "K_i_g_per_L": "K_i", "Y_xs_g_per_g": "Y_xs",
              "alpha_g_per_g": "alpha", "beta_g_per_g_h": "beta"}
CONST_RTOL = 0.01
VAL_TOL = {  # key: (kind, tolerance)
    "X_final_g_per_L": ("rel", 0.010),
    "S_final_g_per_L": ("rel", 0.020),
    "P_final_g_per_L": ("rel", 0.015),
    "V_final_L": ("abs", 0.001),
    "DO_min_mg_per_L": ("abs", 0.030),
    "t_DO_min_h": ("abs", 0.030),
}
PRODUCT_GAP = 0.015
MAX_SEGMENTS = 6
DURATION_SUM_TOL_H = 1e-6

with open(os.path.join(HERE, "truth", "constants.json"), encoding="utf-8") as _fh:
    TRUTH_CONSTANTS = json.load(_fh)
with open(os.path.join(HERE, "truth", "expected.json"), encoding="utf-8") as _fh:
    EXPECTED = json.load(_fh)
with open(os.path.join(HERE, "truth", "design_spec.json"), encoding="utf-8") as _fh:
    SPEC = json.load(_fh)
with open(os.path.join(HERE, "truth", "validation_run.json"), encoding="utf-8") as _fh:
    VALIDATION = json.load(_fh)
K = plant.full_constants(TRUTH_CONSTANTS["identified"])


# ----------------------------------------------------------------------------- strict reading
def _reject_constant(name):
    raise ValueError(f"non-finite number {name} is not allowed")


def _unique_keys(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f"duplicate key {k!r}")
        d[k] = v
    return d


def _read_artifact(path):
    """Read a JSON artifact without following symbolic links (lstat, O_NOFOLLOW, fstat)."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        raise AssertionError(f"{path} does not exist")
    assert stat.S_ISREG(st.st_mode), f"{path} is not a regular file"
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as e:
        raise AssertionError(f"{path} could not be opened safely: {e}")
    with os.fdopen(fd, "rb") as fh:
        assert stat.S_ISREG(os.fstat(fh.fileno()).st_mode), f"{path} is not a regular file"
        raw = fh.read(1_000_000 + 1)
    assert len(raw) <= 1_000_000, f"{path} is larger than 1 MB"
    try:
        return json.loads(raw.decode("utf-8"), parse_constant=_reject_constant,
                          object_pairs_hook=_unique_keys)
    except (ValueError, UnicodeDecodeError) as e:
        raise AssertionError(f"{path} is not strict JSON: {e}")


def _number(v, where):
    assert isinstance(v, (int, float)) and not isinstance(v, bool), f"{where} must be a JSON number"
    v = float(v)
    assert math.isfinite(v), f"{where} must be finite"
    return v


def _exact_keys(obj, keys, where):
    assert isinstance(obj, dict), f"{where} must be a JSON object"
    assert set(obj) == set(keys), f"{where} keys {sorted(obj)} differ from {sorted(keys)}"


def _predictions():
    d = _read_artifact(PRED_PATH)
    _exact_keys(d, ["constants", "validation_run"], "predictions.json")
    _exact_keys(d["constants"], CONST_KEYS, "constants")
    _exact_keys(d["validation_run"], VAL_TOL, "validation_run")
    c = {k: _number(d["constants"][k], f"constants.{k}") for k in CONST_KEYS}
    v = {k: _number(d["validation_run"][k], f"validation_run.{k}") for k in VAL_TOL}
    return c, v


def _segments():
    d = _read_artifact(FEED_PATH)
    _exact_keys(d, ["segments"], "feed_profile.json")
    segs = d["segments"]
    assert isinstance(segs, list) and 1 <= len(segs) <= MAX_SEGMENTS, \
        f"segments must be a list of 1 to {MAX_SEGMENTS} objects"
    out = []
    for i, s in enumerate(segs):
        _exact_keys(s, ["duration_h", "feed_L_per_h"], f"segments[{i}]")
        dur = _number(s["duration_h"], f"segments[{i}].duration_h")
        F = _number(s["feed_L_per_h"], f"segments[{i}].feed_L_per_h")
        assert dur > 0.0, f"segments[{i}].duration_h must be > 0"
        assert SPEC["feed_min_L_per_h"] <= F <= SPEC["feed_max_L_per_h"], \
            f"segments[{i}].feed_L_per_h = {F} outside [{SPEC['feed_min_L_per_h']}, {SPEC['feed_max_L_per_h']}]"
        out.append((dur, F))
    total = math.fsum(d_ for d_, _ in out)
    assert abs(total - SPEC["final_time_h"]) <= DURATION_SUM_TOL_H, \
        f"durations sum to {total} h, not {SPEC['final_time_h']} h"
    return out


def _simulate_design(segs):
    y0 = [SPEC["X0_g_per_L"], SPEC["S0_g_per_L"], SPEC["P0_g_per_L"], SPEC["C0_mg_per_L"], SPEC["V0_L"]]
    try:
        return plant.simulate_reactor(y0, segs, SPEC["kLa_max_per_h"], SPEC["S_F_g_per_L"], K)
    except RuntimeError as e:
        raise AssertionError(f"the feed profile could not be simulated: {e}")


# ----------------------------------------------------------------------------- checks
def test_output_files_well_formed():
    """Both result files exist as regular files (no symbolic links) and are strict JSON with exactly
    the stated keys: finite JSON numbers only (no NaN/Infinity, no booleans or strings as numbers),
    1 to 6 feed segments, every duration > 0, durations summing to 30 h within 1e-6 h, and every
    feed rate inside the stated pump range [0, 0.040] L/h. Basis: the output format in instruction.md."""
    _predictions()
    _segments()


def test_identified_constants():
    """mu_max, K_i, Y_xs, alpha and beta each within 1 % (relative) of the minimiser of the stated
    weighted-least-squares convention. Basis: two optimiser starts agree to < 1e-6 relative and a
    coarser integrator (rtol 1e-6) moves the minimiser by < 4e-5 relative, so 1 % is a >200x margin
    over numerical spread; a different objective (unweighted residuals, no DO trace, Monod kinetics)
    moves at least one constant by more than 1 % (README, calibration)."""
    c, _ = _predictions()
    errors = []
    for key, name in CONST_KEYS.items():
        ref = TRUTH_CONSTANTS["identified"][name]
        if not abs(c[key] - ref) <= CONST_RTOL * abs(ref):
            errors.append(f"{key}={c[key]:.6g} (reference {ref:.6g}, allowed +/- {CONST_RTOL:.0%})")
    assert not errors, "constants outside tolerance: " + "; ".join(errors)


def test_validation_run_predictions():
    """Final X, S, P, V of the validation fed-batch and the value and time of its dissolved-oxygen
    minimum, each within the stated tolerance of the plant model at the convention constants:
    X 1 %, S 2 %, P 1.5 % (relative), V 0.001 L, DO minimum 0.03 mg/L, its time 0.03 h. Basis:
    about 2 to 18 times the 1-sigma propagation of the data noise through the convention fit
    (X 0.46 %, S 0.43 %, P 0.74 %, DO 0.012 mg/L, time 0.0017 h) and > 100x the numerical spread."""
    _, v = _predictions()
    ref = EXPECTED["validation_run"]
    errors = []
    for key, (kind, tol) in VAL_TOL.items():
        allowed = tol * abs(ref[key]) if kind == "rel" else tol
        if not abs(v[key] - ref[key]) <= allowed:
            errors.append(f"{key}={v[key]:.6g} (reference {ref[key]:.6g}, allowed +/- {allowed:.3g})")
    assert not errors, "validation-run predictions outside tolerance: " + "; ".join(errors)


def test_feed_profile_meets_limits():
    """Re-simulating the submitted profile in the plant model (stiff LSODA, rtol 1e-9, segment by
    segment, dissolved oxygen checked on the solver steps plus a 200-per-hour grid with a bounded
    refinement of the minimum) at kLa = kLa_max: C(t) >= 1.40 mg/L for all t in [0, 30 h], final
    volume (exact sum V0 + sum F_i d_i, V is non-decreasing) <= 2.00 L, and S(30 h) <= 0.50 g/L.
    A value on a limit is accepted; anything past it is not. Basis: design limits in instruction.md."""
    segs = _segments()
    r = _simulate_design(segs)
    V_end = plant.fed_volume(SPEC["V0_L"], segs)
    errors = []
    if not r["DO_min"] >= SPEC["DO_min_mg_per_L"]:
        errors.append(f"dissolved oxygen falls to {r['DO_min']:.6f} mg/L at t = {r['t_DO_min']:.4f} h "
                      f"(limit {SPEC['DO_min_mg_per_L']} mg/L)")
    if not V_end <= SPEC["V_max_L"]:
        errors.append(f"final volume {V_end:.9f} L exceeds {SPEC['V_max_L']} L")
    if not r["S"] <= SPEC["S_final_max_g_per_L"]:
        errors.append(f"final sugar {r['S']:.6f} g/L exceeds {SPEC['S_final_max_g_per_L']} g/L")
    assert not errors, "; ".join(errors)


def test_feed_profile_product():
    """Total product P(30 h) * V(30 h) of the re-simulated profile is at least 98.5 % of the
    best-known value for this design problem (48.12 g, found author-side by multi-start SLSQP on
    6 segments at the convention constants). Basis: designs from correct optimisation reach
    99.85 % to 99.88 % of it (reference solution with a 0.3 % DO margin, an independent
    simplex-search/DO-tracking method, a design with 0.5 % margins on the limits) and an unpolished
    DO-tracking start with hand-chosen segment lengths 99.3 %, so 1.5 % leaves room for any
    sensible safety margin; ignoring the oxygen limit, Monod kinetics or a textbook exponential
    feed fail the limits instead (README calibration)."""
    segs = _segments()
    r = _simulate_design(segs)
    best = EXPECTED["design"]["best_known_PV_g"]
    PV = r["P"] * r["V"]
    assert PV >= (1.0 - PRODUCT_GAP) * best, \
        f"P*V = {PV:.4f} g is below {(1 - PRODUCT_GAP):.1%} of the best-known {best:.4f} g"
