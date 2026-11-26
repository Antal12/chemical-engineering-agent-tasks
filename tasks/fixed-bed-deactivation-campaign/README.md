# Fixed-bed deactivation campaign

## Summary

A gas-phase fixed bed converts A to B (first order, equimolar) over a catalyst that cokes by
**parallel fouling**: coke forms from A, so the local fouling rate is proportional to the local
concentration of A. The inlet dies first and a deactivation front travels down the bed over a
campaign of about eleven months; the operators raise the bed temperature to hold the conversion.
The agent must

1. identify five withheld constants (k_ref, E, k_d,ref, E_d, d) from 414 noisy laboratory
   conversion points (8 deactivation runs at 4 temperatures and 2 feed concentrations, plus 6
   initial-activity points) with a stated weighted-least-squares convention;
2. predict the industrial bed under a stated operating plan: exit conversion at five times and the
   activity at the bed inlet, middle and outlet at day 300;
3. design a temperature-on-stream program (at most 4 points, piecewise linear, ramp limit
   0.30 K/day, 630 to 700 K) that keeps the exit conversion at or above 0.92 at every instant and
   whose run length is within 1 % of the best-known value (321.805 days).

The checking side re-simulates the submitted program in `tests/plant.py` at the convention
constants, checks the conversion continuously (samples at most 0.05 day apart on every segment,
then a bounded Brent refinement around each of the deepest sampled local minima, up to 20 per
segment) and every limit exactly.

## What the agent must do

- Implement the stated model: pseudo-steady plug flow `u dC/dz = -rho_b k a C` coupled with the
  local fouling law `da/dt = -k_d (C/C_ref) a^d`, with `u` and `C_A0` from the ideal-gas law at the
  current bed temperature (method of lines in z is the natural route).
- Fit the five constants to all 414 rows of `lab_conversion.csv` by the stated weighted least
  squares (divisors = the stated measurement uncertainties).
- Simulate the industrial bed (catalyst mass from L, D, rho_b) under the piecewise-linear plan.
- Optimise a 4-point program for the run length under a continuous conversion constraint, a ramp
  limit and temperature bounds, and leave a small numerical margin.
- Write `/root/results/predictions.json` and `/root/results/temperature_program.json`.

## Physics basis

| law / constant | value used | typical range | why realistic |
|---|---|---|---|
| A → B, first order, equimolar gas reaction, rate k a C_A per kg catalyst | – | – | skeletal isomerisation-type reaction over a solid acid; equimolar so the flow is constant along the bed |
| isothermal pseudo-steady plug flow, negligible pressure drop | L/d_p ≈ 1800 for 3 mm pellets, u = 0.22 m/s | – | the gas residence time (≈ 24 s) is more than 10⁵ times shorter than the deactivation time, so the gas phase is quasi-steady; the packed-bed pressure-drop correlation gives ≈ 0.14 bar of 10 bar |
| ideal-gas velocity and feed concentration at the bed temperature | C_A0 = 66 mol/m³ at 639 K, 60 mol/m³ at 700 K | – | the only temperature effect besides the rate constants |
| parallel fouling, da/dt = −k_d (C_A/C_ref) a^d | first order in C_A, d ≈ 1.55 | d = 1 to 3 in the classic power-law deactivation kinetics, coke from the reactant | the local C_A dependence is what produces a moving front |
| E (convention value) | 91.8 kJ/mol | 60 to 150 kJ/mol for acid-catalysed isomerisation | |
| k_ref at 650 K | 1.90 × 10⁻⁴ m³/(kg s) | gives WHSV ≈ 0.75 h⁻¹ (for a molar mass of 56 g/mol) at 92 % conversion | industrial WHSV 0.5 to 5 h⁻¹ |
| E_d (convention value) | 147.9 kJ/mol | 100 to 200 kJ/mol; E_d > E for coking | makes "hotter = faster death" the central trade-off |
| k_d,ref at 650 K and C_A = 10 mol/m³ | 1.52 × 10⁻³ 1/day | – | gives an 11-month campaign and a 61 K start-to-end temperature rise (typical 30 to 80 K) |
| industrial bed | L = 5.5 m, D = 2.8 m, rho_b = 720 kg/m³ (W = 24.4 t), F = 260 mol/s, 10 bar, y_A = 0.35 | rho_b 500 to 900 kg/m³, u 0.1 to 1 m/s | |
| laboratory bed | 1.5 g, 4 bar, 650 to 710 K, y_A = 0.15 and 0.60, 27 to 104 NmL/min, fresh X ≈ 0.65 | – | integral (not differential) lab reactor, so the lab bed itself has an axial profile |
| measurement noise | sigma_X = 0.004 (deactivation runs), 0.003 (initial activity), Gaussian, seeded | GC repeatability 0.2 to 0.5 % absolute | χ²/dof at the convention minimiser = 430.6/409 = 1.05 |
| limits | X ≥ 0.92, 630 ≤ T ≤ 700 K, ramp ≤ 0.30 K/day, ≤ 4 points | – | end-of-run temperature (metallurgy, selectivity) and an operating ramp limit |

The generator constants (`authoring/make_data.py`) are k_ref = 1.9 × 10⁻⁴, E = 92.0 kJ/mol,
k_d,ref = 1.5 × 10⁻³ 1/day, E_d = 150 kJ/mol, d = 1.6. They are **not** the scored truth.

## Identification convention and why it is needed

The scored constants are the minimiser of S(θ) = Σ ((X_i − X_model,i)/σ_i)² over all 414 rows, with
the exact model for each run, k_ref, k_d,ref > 0 and 1 ≤ d ≤ 3. With 414 noisy points the
generator values are not recoverable exactly (d is known only to ±0.11), so any other choice
(unweighted fit, one run at a time, differential-reactor shortcuts) gives a different, equally
defensible answer. The convention makes the truth unique. It is computed with `tests/plant.py`
(method of lines, fourth-order cubic quadrature in z with 400 intervals, DOP853 with rtol 1e-10):

| check | result |
|---|---|
| two starts (far apart) | agree to 1.1 × 10⁻⁷ relative |
| 800 vs 400 axial intervals | constants agree to 1.1 × 10⁻⁷ relative |
| program conversion, 400 vs 1600 intervals | agree to 1 × 10⁻¹² |
| convention constants | k_ref = 1.903227 × 10⁻⁴ m³/(kg s), E = 91 776.2 J/mol, k_d,ref = 1.519861 × 10⁻³ 1/day, E_d = 147 876.7 J/mol, d = 1.54961 |
| one-standard-error (linearised) | 0.118 %, 154 J/mol, 1.81 %, 1 923 J/mol, 0.112 |

## Tolerances and design limits (measured rationale)

**Constants and predictions.** Rule: half of the linearised one-standard-error uncertainty that the
data noise puts on each quantity (from (JᵀJ)⁻¹ at the minimiser, propagated through the plant with
central differences), rounded down to one significant digit; conversions never tighter than 0.001.

| quantity | truth | 1 σ (noise) | tolerance |
|---|---|---|---|
| k_ref | 1.90323e-4 | 0.118 % | 0.05 % |
| E | 91 776 J/mol | 154 | 70 |
| k_d,ref | 1.51986e-3 | 1.81 % | 0.9 % |
| E_d | 147 877 J/mol | 1 923 | 900 |
| d | 1.5496 | 0.112 | 0.05 |
| X day 0 / 90 / 180 / 270 / 300 | 0.94595 / 0.90045 / 0.91808 / 0.90386 / 0.86004 | 0.0002 / 0.0012 / 0.0040 / 0.0132 / 0.0223 | 0.001 / 0.001 / 0.002 / 0.006 / 0.01 |
| a inlet / middle / outlet, day 300 | 0.1104 / 0.2828 / 0.7037 | 0.020 / 0.030 / 0.021 | 0.009 / 0.01 / 0.01 |

Spread between correct implementations (reference solution with a trapezoid grid of 400/800
intervals, the independent finite-volume method, and the plant): at most 1.7 × 10⁻⁶ in d,
4.3 × 10⁻⁷ relative in k_d,ref, 3.3 × 10⁻⁷ in any activity and 1.0 × 10⁻⁷ in any conversion,
i.e. more than 1000 times below every tolerance. Even a very coarse but correct trapezoid grid
stays inside: with 10 axial intervals the largest errors are 4.2 × 10⁻⁴ in X, 3.7 × 10⁻⁴ in a and
2.6 × 10⁻³ in d (`authoring/controls/coarse_grid_check.py`).

**Design.** Limits are checked exactly in double precision (a value on a bound is accepted, one
double beyond is rejected; both confirmed with crafted artifacts, see the edge-case table). The
conversion is checked continuously in the plant (error below 1e-9). The best-known run length is
321.805 days (multi-start SLSQP, 8 random starts, all within 1e-6 days of each other, made exactly
feasible for the continuous check):

| program | run length | vs best |
|---|---|---|
| best-known 4-point: (0, 639.28 K), (114.70, 651.44), (205.57, 665.13), (321.81, 700.00) | 321.805 d | – |
| required (99.0 %) | 318.587 d | −1.0 % |
| best 3-point | 317.40 d | −1.37 % |
| best single ramp | 285.62 d | −11.2 % |

The last segment of the best program runs exactly at the ramp limit, so the ramp limit binds.
Measured run-length cost of a conversion safety margin (`authoring/margin_cost.py`): 1e-4 →
0.05 %, 5e-4 → 0.25 %, 1e-3 → 0.51 %, 2e-3 → 1.02 %. The 1 % gap therefore admits any correct
design with a margin up to about 0.002 in X (far above the 1e-5 numerical error of a reasonable
implementation), and both independent correct designs (0.05 % and 0.10 % below best) are inside.

## Why it is hard (the trap, measured)

1. **The lab data cannot tell the right axial model from a lumped one, the plant can.** The lab
   bed runs at 65 % conversion, so C_A drops to a third along it. A model that lets the whole bed
   deactivate uniformly at the feed concentration (the usual "differential reactor" shortcut)
   fits the lab data **exactly as well** (S = 430.6 in both cases) but with k_d,ref 38 % low and
   d = 1.20 instead of 1.55 (3 σ). Extrapolated to the 92 %-conversion industrial bed, where the
   outlet sees only 8 % of the inlet concentration, it is badly wrong: used consistently it
   predicts X(300) = 0.51 instead of 0.86 and designs a 105-day run; its constants used in the
   correct plant model design a 420-day run whose conversion falls to 0.80.
2. **Concentration-independent fouling** cannot fit the two feed concentrations (S = 16 524 vs
   430.6), predicts a flat activity profile (0.32 everywhere instead of 0.11 / 0.28 / 0.70) and
   its program fails the target: the conversion falls to 0.905 at day 200.
3. **Ignoring the ideal-gas temperature dependence** of u and C_A0 shifts E by −5.6 kJ/mol (36 σ);
   the predictions still look acceptable, but the program fails the target (0.915 at the end).
4. **Design structure.** Holding 700 K from the start kills the catalyst in 194 days (60 % of
   best); the best constant temperature (691.5 K) gives 196 days; one linear ramp 286 days; three
   points 317 days. Only a 4-point program that starts at the lowest feasible temperature, raises
   it slowly while the outlet is still fresh, and starts the final maximum-rate ramp early enough
   for the ramp limit reaches the 1 % gap. During authoring, a first version of the independent
   design (differential evolution with a penalty on the raw break-point variables) stalled in the
   3-point basin at 317.1 days, below the requirement; the touching-chord formulation that
   replaced it reaches 321.47 days.

## Calibration (scored by the real checking image, `tests/test.sh`)

| run | what it does | reward | failed checks / reason |
|---|---|---|---|
| oracle (`solution/solve.py`) | stated model, trapezoid 400/800 intervals, SLSQP from 3 starts, margin 1e-4 | **1** | – (run 321.651 d, −0.05 %) |
| independent correct method (`authoring/controls/independent_method.py`) | finite volumes (1000 cells, exact exponential decay per cell), LSODA, Levenberg–Marquardt with d = 1 + e^q, touching-chord shooting + Nelder–Mead, margin 2e-4 | **1** | – (run 321.472 d, −0.10 %) |
| no output | nothing written | **0** | all five (missing files) |
| uniform fouling | concentration-independent da/dt = −k_d a^d | **0** | constants, conversion, activity, program (X falls to 0.905 at day 200) |
| lumped feed concentration | whole bed at the feed concentration, used consistently | **0** | constants, conversion, activity, run length 104.5 d |
| lumped lab, axial plant | lumped constants, correct plant model | **0** | constants, conversion, activity, program (X falls to 0.797 at day 420) |
| fixed gas velocity | ideal-gas T dependence ignored | **0** | constants (E off by 5.6 kJ/mol), program (X falls to 0.915) |
| hold T_max | correct predictions, 700 K from day 0 | **0** | run length 193.7 d |
| best constant T | correct predictions, 691.5 K | **0** | run length 195.9 d |
| single ramp | correct predictions, best 2-point program | **0** | run length 285.5 d |
| three points | correct predictions, best 3-point program | **0** | run length 317.2 d (< 318.587) |

Edge cases (`authoring/controls/edge_cases.py`, all from the oracle output): a symbolic link to
`/tests/truth/expected.json`, NaN, a boolean or a string as a number, an extra key, a duplicate
key, five points, t0 = 1e-9, T one double above 700 K, the last ramp one double too steep, and the
run extended by 2 days all score 0; a program with T exactly 700 K and the last ramp exactly
equal to 0.30 · Δt in double precision scores 1.

Open-source task runner (version 0.25) with Docker: the oracle agent scores 1 and the no-op agent
scores 0, with no exception in either trial (trial folders under
`authoring/fixed-bed-deactivation-campaign/trials/`).

## Runtime

- Reference solution: 13 s wall on 2 CPUs locally (fit about 3 s, design about 8 s); well under
  the 15-minute budget.
- Checking: pytest takes 0.2 to 0.4 s (one program simulation and the dense conversion scan);
  the whole `test.sh` including the hash check and interpreter start-up is below 5 s and the
  container run below 12 s on a loaded host. The verifier timeout is 600 s.
- Author-side truth (`make_truth.py`): about 80 s on 1 CPU.

## Reproducibility

- Images: `python:3.11.9-slim-bookworm@sha256:8fb0…c317`; agent image numpy 1.26.4, scipy
  1.13.0; checking image adds pytest 8.4.1, pytest-json-ctrf 0.3.5, iniconfig 2.3.1, packaging
  26.3, pluggy 1.6.0, pygments 2.21.0. Thread counts are pinned by environment variables.
- Data: `authoring/fixed-bed-deactivation-campaign/make_data.py` (seed 20261126; sampling-time
  jitter and Gaussian noise from one generator).
- Truth: `make_truth.py` (convention fit from two starts, covariance, predictions, best-known
  design, `tests/truth/*.json` and `SHA256SUMS.txt`, which also covers `plant.py`,
  `test_outputs.py` and `decide.py`).
- Everything else: `run_calibration.sh` regenerates data and truth, runs the oracle, the
  independent method and all controls, and scores them with the checking image.
