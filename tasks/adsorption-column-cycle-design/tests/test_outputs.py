"""Verifier for adsorption-column-cycle-design.

Reads the agent artifacts /root/results/predictions.json and /root/results/design.json
(symlink-safe, strict JSON, exact keys). Predictions are compared with /tests/truth/expected.json,
which holds the plant model /tests/plant.py run at the convention constants (the minimiser of the
stated weighted least-squares objective on the shipped lab data). The cycle design is re-simulated
in /tests/plant.py at those constants and every limit is checked exactly.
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
DESIGN_PATH = os.path.join(RESULTS, "design.json")
MAX_BYTES = 65536

# Tolerances (stated in instruction.md; basis in README.md, section "Tolerances").
TOL_CONST_REL = {"q_max_mol_per_kg": 0.01, "K_ref_m3_per_mol": 0.03,
                 "dH_ads_J_per_mol": 0.03, "k_ldf_per_s": 0.03}
TOL_TIME_REL = 0.01          # t05_h and t50_h
TOL_Z50_M = 0.005            # front mid-point position, absolute
TOL_MTZ_M = 0.010            # front width, absolute
MAX_STEP_H = 24.0            # stated upper bound on the adsorption step

PRED_KEYS = {"constants": ["q_max_mol_per_kg", "K_ref_m3_per_mol", "dH_ads_J_per_mol",
                           "k_ldf_per_s"],
             "plant_prediction": ["t05_h", "t50_h", "z50_m", "mtz_width_m"]}
DESIGN_KEYS = ["bed_length_m", "adsorption_step_h"]

with open(os.path.join(HERE, "truth", "expected.json"), encoding="utf-8") as _fh:
    EXPECTED = json.load(_fh)
_DESIGN_EVAL = {}


def _read_artifact(path):
    """Read a regular file without following symbolic links (lstat, O_NOFOLLOW, fstat)."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        raise AssertionError(f"missing artifact {path}")
    assert stat.S_ISREG(st.st_mode), f"{path} is not a regular file"
    assert st.st_size <= MAX_BYTES, f"{path} is larger than {MAX_BYTES} bytes"
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as e:
        raise AssertionError(f"cannot open {path} safely: {e}")
    with os.fdopen(fd, "rb") as fh:
        assert stat.S_ISREG(os.fstat(fh.fileno()).st_mode), f"{path} is not a regular file"
        data = fh.read(MAX_BYTES + 1)
    assert len(data) <= MAX_BYTES, f"{path} is larger than {MAX_BYTES} bytes"
    return data.decode("utf-8")


def _no_constants(name):
    raise ValueError(f"non-finite JSON constant {name}")


def _no_duplicates(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError(f"duplicate keys in {keys}")
    return dict(pairs)


def _strict_json(path):
    text = _read_artifact(path)
    try:
        return json.loads(text, parse_constant=_no_constants, object_pairs_hook=_no_duplicates)
    except ValueError as e:
        raise AssertionError(f"{path}: invalid JSON ({e})")


def _number(v, where):
    assert type(v) in (int, float), f"{where} must be a JSON number, got {type(v).__name__}"
    assert math.isfinite(v), f"{where} must be finite"
    return float(v)


def _object(obj, keys, where):
    assert type(obj) is dict, f"{where} must be a JSON object"
    assert sorted(obj) == sorted(keys), f"{where} keys {sorted(obj)} != {sorted(keys)}"
    return {k: _number(obj[k], f"{where}.{k}") for k in keys}


def _predictions():
    doc = _strict_json(PRED_PATH)
    assert type(doc) is dict and sorted(doc) == sorted(PRED_KEYS), \
        f"predictions.json top-level keys must be {sorted(PRED_KEYS)}"
    return {sec: _object(doc[sec], keys, sec) for sec, keys in PRED_KEYS.items()}


def _design():
    return _object(_strict_json(DESIGN_PATH), DESIGN_KEYS, "design")


def _theta():
    c = EXPECTED["constants"]
    return (c["q_max_mol_per_kg"], c["K_ref_m3_per_mol"], c["dH_ads_J_per_mol"], c["k_ldf_per_s"])


def _rel_check(got, want, tol, name):
    err = abs(got - want) / abs(want)
    assert err <= tol, f"{name} = {got:.6g}, reference {want:.6g}: relative error {err:.4f} > {tol}"


def test_identified_constants():
    """The four constants must match the minimiser of the stated weighted least-squares
    convention: q_max within 1 %, K_ref, dH_ads and k_ldf within 3 % (relative). Basis: two
    independent correct implementations agree to 3e-5; the linearised noise standard errors are
    0.23 %, 1.5 %, 2.3 % and 0.75 %; a too-coarse grid shifts k_ldf by +3 to +8 %."""
    got = _predictions()["constants"]
    want = EXPECTED["constants"]
    for k, tol in TOL_CONST_REL.items():
        _rel_check(got[k], want[k], tol, k)
    assert got["dH_ads_J_per_mol"] < 0.0, "adsorption enthalpy must be negative"


def test_plant_breakthrough_times():
    """Fresh 0.80 m plant column at 318.15 K: t05 and t50 within 1 % (relative) of the
    converged model at the convention constants. Basis: correct methods agree to 1e-5; the
    noise-propagated standard errors are 0.9 % and 0.6 %; equilibrium theory and the lab-
    temperature isotherm are 20 % and 26 % late, a 20-cell upwind grid is 4.5 % early."""
    got = _predictions()["plant_prediction"]
    want = EXPECTED["plant_prediction"]
    for k in ("t05_h", "t50_h"):
        _rel_check(got[k], want[k], TOL_TIME_REL, k)


def test_plant_loading_front():
    """Loading front in the fresh plant column at 4.0 h: z50 within 5 mm and the 10-90 % front
    width within 10 mm (absolute). Basis: correct methods agree to 5e-6 m; noise-propagated
    standard errors 2.6 mm and 3.8 mm; equilibrium theory gives zero width (true 0.249 m)."""
    got = _predictions()["plant_prediction"]
    want = EXPECTED["plant_prediction"]
    dz = abs(got["z50_m"] - want["z50_m"])
    assert dz <= TOL_Z50_M, f"z50_m = {got['z50_m']:.5f}, reference {want['z50_m']:.5f}"
    dw = abs(got["mtz_width_m"] - want["mtz_width_m"])
    assert dw <= TOL_MTZ_M, \
        f"mtz_width_m = {got['mtz_width_m']:.5f}, reference {want['mtz_width_m']:.5f}"


def _evaluate(design):
    key = (design["bed_length_m"], design["adsorption_step_h"])
    if key not in _DESIGN_EVAL:
        _DESIGN_EVAL[key] = plant.evaluate_design(_theta(), *key)
    return _DESIGN_EVAL[key]


def test_cycle_design_meets_limits():
    """Two-bed cycle design re-simulated in the plant model at the convention constants: bed
    length in [0.10, 1.20] m, step no longer than 24 h and not shorter than the regeneration time
    2.0 h + 3.0 h/m * L, outlet c/c_F never above 0.050 and its step average not above 0.014.
    Every limit is exact (a value on the bound is allowed, one past it is not)."""
    d = _design()
    L, t_A = d["bed_length_m"], d["adsorption_step_h"]
    lo, hi = plant.CYCLE["L_min"], plant.CYCLE["L_max"]
    assert lo <= L <= hi, f"bed length {L} m outside [{lo}, {hi}]"
    assert t_A <= MAX_STEP_H, f"adsorption step {t_A} h longer than {MAX_STEP_H} h"
    t_reg = plant.regeneration_time_h(L)
    assert t_A >= t_reg, f"adsorption step {t_A} h shorter than the regeneration time {t_reg} h"
    ev = _evaluate(d)
    assert ev["y_peak"] <= plant.CYCLE["y_peak_max"], \
        f"peak outlet fraction {ev['y_peak']:.6f} > {plant.CYCLE['y_peak_max']}"
    assert ev["y_avg"] <= plant.CYCLE["y_avg_max"], \
        f"step-average outlet fraction {ev['y_avg']:.6f} > {plant.CYCLE['y_avg_max']}"


def test_cycle_design_productivity():
    """Adsorbent productivity u_s * 3600 / (2 rho_b L) (feed m3 per kg of adsorbent in both beds
    per hour) must be at least 97 % of the best-known feasible design (L = 0.6114 m). Basis:
    feasible designs from two correct methods with 0.5 % and 1 % length margins reach 99.5 % and
    99.0 %; the noise-propagated standard error of the best length is 2.5 %; a 50-cell upwind
    grid reaches only 95.8 %."""
    d = _design()
    p = plant.productivity(d["bed_length_m"])
    p_best = EXPECTED["best_design"]["productivity_m3_per_kg_h"]
    need = (1.0 - plant.CYCLE["productivity_gap"]) * p_best
    assert p >= need, f"productivity {p:.5f} m3/(kg h) < {need:.5f} (best known {p_best:.5f})"
