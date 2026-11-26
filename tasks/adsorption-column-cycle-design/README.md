# adsorption-column-cycle-design

## Summary

A warm process air stream (45 °C) carries a dilute aromatic solvent vapour, which is removed in a
two-bed adsorber of activated-carbon-like granules: one bed adsorbs while the other is
steam-regenerated. The agent gets gravimetric isotherms at three temperatures and two lab
breakthrough curves at 25 °C, all with stated uncertainties and seeded noise. It must:

1. identify four constants of a stated column model (Langmuir capacity, the affinity at 298.15 K,
   the van 't Hoff adsorption enthalpy, and the linear-driving-force coefficient) by a stated
   joint weighted least-squares convention, solving the axially dispersed PDE model to grid
   convergence;
2. predict a fresh 0.80 m plant column at plant conditions (5 % and 50 % breakthrough times, and
   the mid-point and width of the loading front at 4.0 h);
3. choose the bed length and adsorption step time of the two-bed cycle so that the outlet never
   exceeds 5 % of the feed, the step-averaged outlet stays at or below 1.4 %, the regeneration of
   the other bed (which takes longer for longer beds) finishes within the step, and the adsorbent
   productivity is within 3 % of the best feasible design.

The verifier compares the constants and predictions with the convention truth and re-simulates
the submitted design in `tests/plant.py`, checking every limit exactly.

## What the agent must do

- Read `/root/data/isotherms.csv` (24 points), `/root/data/breakthrough_lab.csv` (206 samples,
  runs B1 and B2) and `/root/data/setup.json`.
- Write a method-of-lines solver for the stated model (Danckwerts conditions, LDF uptake, Langmuir
  isotherm with van 't Hoff affinity) that is converged on its grid, fit all four constants jointly,
  extrapolate the isotherm to 318.15 K, include the residual loading (heel) of a regenerated bed,
  and search the design space (bed length and step time).
- Write `/root/results/predictions.json` and `/root/results/design.json`.

## Physics basis

| Law or constant | Value in this task | Typical range in practice | Why it is realistic |
|---|---|---|---|
| Langmuir isotherm, q_max | 3.528 mol/kg (convention value) | 2 to 6 mol/kg for aromatic VOCs on activated carbon | about 0.32 g/g for a C7 aromatic, near micropore filling |
| Affinity K_ref at 298.15 K | 110.5 m3/mol (= 44.6 kPa^-1 in partial pressure) | 1 to 500 kPa^-1 for aromatics on carbon | strongly favourable isotherm: K c_F = 5.5 in the lab feed |
| van 't Hoff, ΔH_ads | -43.7 kJ/mol | -35 to -65 kJ/mol (isosteric heats of VOCs on carbon) | K falls 3.0x from 25 °C to 45 °C |
| LDF coefficient k_LDF | 4.44e-4 1/s, independent of T and velocity | 1e-4 to 1e-2 1/s for 2 to 4 mm granules | intraparticle diffusion control (Glueckauf 15 D_e c_F/(R_p^2 ρ_p q_F) with surface diffusion) |
| Axial dispersion D_L = d_p v / Pe_p, Pe_p = 2 | D_L = 3.75e-4 m2/s (lab B1) to 1.5e-3 m2/s (plant) | Pe_p ≈ 2 for gas flow at Re_p > 10 | Re_p ≈ 20 (lab B1) to 70 (plant) |
| Bed voidage ε, bulk density ρ_b, d_p | 0.40, 450 kg/m3, 3.0 mm | 0.35 to 0.45, 400 to 550 kg/m3, 2 to 4 mm | granular activated carbon |
| Danckwerts boundary conditions | closed-closed vessel | standard for packed beds | dispersion boundary layer of thickness D_L/v = 1.5 mm |
| Lab column | L = 0.10 m, ID 30 mm, 25 °C, c_F = 0.050 mol/m3 (≈1200 ppmv), u_s = 0.10 and 0.25 m/s | bench breakthrough rigs | D/d_p = 10; the 10 to 90 % rise takes 27 % (B1) and 64 % (B2) of the stoichiometric time, so k_LDF is well identified |
| Plant feed | 45 °C, u_s = 0.40 m/s, c_F = 0.100 mol/m3 (≈2600 ppmv, ≈9 g/m3) | 0.2 to 0.5 m/s; 2 to 20 g/m3 for solvent recovery | warm dryer exhaust |
| Residual loading after regeneration | 0.15 mol/kg, uniform | heels 3 to 30 % of capacity after steaming | 5.4 % of q_F at plant conditions |
| Regeneration time | 2.0 h + 3.0 h/m × L | steaming at a fixed boiler rate scales with bed mass; drying and cooling fixed | 3.8 h for the best bed |
| Outlet limits | peak 5 % of feed (0.46 g/m3), step average 1.4 % (≈130 mg/m3) | VOC emission limits 20 to 150 mg C/m3 | average limit is a typical permit value |
| Measurement noise | isotherm σ_q = 0.008 + 0.015 q mol/kg; detector σ_y = 0.010 | gravimetric balances 1 to 2 %; FID 0.5 to 2 % of span | seeded Gaussian noise, slightly negative readings kept |

Numerical convention: cell-centred finite volumes on a uniform 0.5 mm grid (central differences
for convection and dispersion, the exact Danckwerts flux u_s c_F at the inlet face, the
zero-gradient quadratic outlet value c_L = c_N + (c_N - c_{N-1})/8), BDF with an analytic sparse
Jacobian at rtol 1e-8, atol 1e-11 on scaled states. Grid justification (convention constants,
plant column and best design):

| Cell size | t05 (h) | t50 (h) | z50 (m) | front width (m) | y_avg at best design | run time (s) |
|---|---|---|---|---|---|---|
| 4.0 mm | 5.80099 | 6.73495 | 0.48326 | 0.24871 | 0.0140181 | 0.7 |
| 2.0 mm | 5.80165 | 6.73479 | 0.48328 | 0.24866 | 0.0140043 | 0.8 |
| 1.0 mm | 5.80181 | 6.73475 | 0.48329 | 0.24865 | 0.0140009 | 1.3 |
| **0.5 mm (reference)** | **5.80185** | **6.73474** | **0.48329** | **0.24864** | **0.0140000** | 2.3 |
| 0.25 mm | 5.80186 | 6.73474 | 0.48329 | 0.24864 | 0.0139998 | 3.8 |

The error falls 4x per halving (second order), and the 0.5 mm grid is within 1e-5 h of the
0.25 mm grid. The cell Peclet number u_s Δz/(ε D_L) = Δz/1.5 mm is below 1 on the reference
grid, so central differencing is monotone there, and the Jacobian of the transport operator is
constant, which keeps one design simulation at about 0.6 s on 1 CPU.

## Identification convention and why it is needed

The constants are defined as the minimiser of one joint weighted least-squares objective over all
24 isotherm residuals (divided by the stated σ_q) and all 206 breakthrough residuals (divided by
σ_y = 0.010), with the breakthrough model solved to grid convergence. The data were generated with
q_max = 3.52 mol/kg, K_ref = 112 m3/mol, ΔH_ads = -43.8 kJ/mol and k_LDF = 4.4e-4 1/s
(`authoring/make_data.py`), but the scored truth is the convention minimiser: 3.5281, 110.53,
-43.696 kJ/mol and 4.4422e-4. These differ from the generator by 0.2 %, 1.3 %, 0.2 % and 1.0 %,
which is of the same size as the noise standard errors (0.23 %, 1.45 %, 2.3 %, 0.75 %). Without a
stated convention, different but reasonable estimators (unweighted, fitting one run at a time,
isotherm first) would give different "right" answers. `authoring/make_truth.py` computes the
minimiser with `tests/plant.py` from two distant starts ((3.0, 60, -30 kJ/mol, 1.5e-3) and
(4.5, 250, -60 kJ/mol, 1.5e-4)). They agree to 3e-8 (relative), with S = 187.50 for 226 degrees of
freedom. Refitting on a 0.25 mm grid moves the constants by at most 8e-5 (relative).

## Tolerances and design limits

Correct-method spread is oracle versus the independent method. Noise SE is the linearised standard
error from the weighted Jacobian (`authoring/sensitivity.py`). The smallest wrong-method error is the
closest any wrong control comes.

| Quantity | Tolerance | Correct-method spread | Noise SE | Smallest wrong-method error |
|---|---|---|---|---|
| q_max | 1 % rel. | 6e-6 | 0.23 % | 0.98 % (20-cell upwind, caught by K_ref and k) |
| K_ref | 3 % rel. | 6e-6 | 1.45 % | 4.8 % (20-cell upwind) |
| ΔH_ads | 3 % rel. | 6e-6 | 2.3 % | 1.4 % (20-cell upwind, caught elsewhere) |
| k_LDF | 3 % rel. | 3e-5 | 0.75 % | 3.1 % (50-cell upwind); equilibrium theory has no finite value |
| t05 | 1 % rel. | 2e-6 | 0.88 % | -1.8 % (50-cell upwind), +20 % (equilibrium), +26 % (lab-T isotherm) |
| t50 | 1 % rel. | 9e-6 | 0.56 % | +3.4 % (equilibrium), +17 % (lab-T isotherm) |
| z50 at 4.0 h | 5 mm abs. | 0.004 mm | 2.6 mm | -5.1 mm (20-cell upwind), -24 mm (equilibrium), -69 mm (lab-T) |
| Front width at 4.0 h | 10 mm abs. | 0.004 mm | 3.8 mm | +11.3 mm (50-cell upwind), -249 mm (equilibrium) |
| Productivity | at least 97 % of best | shortest feasible L agrees to 1e-4 | 2.5 % on best L | 95.8 % (50-cell upwind) |

The tolerances are 1.1 to 4.3 noise standard errors, so only the stated convention lands inside them
reliably. They are more than 100 times the spread between correct methods and wider than the error
of a moderately converged solver: first-order upwind with 100 cells per column (8 mm plant cells)
is still inside every tolerance. They are tighter than every structural error measured.

Design limits, all checked exactly on the re-simulated step (a value on a limit is allowed):
0.10 m ≤ L ≤ 1.20 m; t_A ≤ 24 h; t_A ≥ 2.0 + 3.0 L (computed in double precision); max of
c_out/c_F over [0, t_A] ≤ 0.050 (sampled every 30 s plus every integrator step; the outlet reaches
the heel-leakage plateau within 10 s and never decreases after that, so the maximum is at t_A); step average ≤ 0.014 (integrated
as an extra ODE state). The outlet only rises during a step, so for any L the best step is the
smallest one allowed, t_A = t_R(L). The best design is the minimum L that meets both outlet limits
at t_A = t_R(L): L = 0.61136 m, t_A = 3.8341 h, P = 2.6171 m3/(kg h), with the average limit
binding (0.0140000) and the peak at 0.0460. If only the peak limit were checked, the bed could be
0.60656 m, but that design averages 0.01424 and is infeasible, so both limits matter. The 3 % gap
admits L ≤ 0.6303 m. The oracle (0.5 % length margin) reaches 99.5 % and the independent method
(1 % margin) 99.0 %. The gap is about 1.2 noise standard errors of the best length, so a
design built on wrong physics cannot reach it by luck.

## Why it is hard (measured traps)

The plant differs from the lab in temperature, velocity, length and initial state, so a correct
answer needs the full model and nothing can be scaled directly from the lab curves.

1. **Equilibrium (shock-wave) theory without mass-transfer resistance.** The front is a step at
   t_s = L(ρ_b q_F + ε c_F)/(u_s c_F) = 6.96 h, but the converged model reaches 5 % at 5.80 h
   (+20 %). Its front width is 0 against 0.249 m. Sized on the shock (heel leakage included), the
   cycle uses L = 0.377 m and t_A = 3.13 h, and the real outlet then reaches 0.597 of the feed,
   12 times the limit.
2. **Isotherm at the lab temperature.** K falls from 110.5 to 36.5 m3/mol between 25 °C and 45 °C.
   Using the 25 °C isotherm overstates the plant capacity q_F by 17 % (3.235 against
   2.769 mol/kg), sharpens the front (separation factor 0.083 against 0.215) and understates the
   heel leakage 3 times (0.40 % against 1.22 % of feed, which uses most of the 1.4 % average
   budget). t05 is 26 % late, and the design (L = 0.420 m) peaks at 0.49.
3. **Coarse grid with first-order upwinding.** Numerical dispersion v Δz/2 smears the front, and
   the fit partly compensates with a larger k_LDF and K_ref, which do not transfer to the longer,
   faster plant bed. With 20 cells per column: k +8.1 %, K_ref +4.8 %, t05 -4.5 %, front width
   +32 mm, and the design is conservative at L = 0.678 m, only 90.2 % of the best productivity.
   With 50 cells: k +3.1 %, t05 -1.8 %, width +11 mm, 95.8 % productivity. With 100 cells every
   check is met (reward 1), which marks where the tolerances stop admitting numerical error.
4. **Clean-bed design (heel ignored).** Predictions are correct, but the design starts from
   q = 0. This overstates the working capacity and misses the heel leakage, so L = 0.554 m and the
   real outlet peaks at 0.125.

## Calibration (scored by the real verifier)

Every row was scored by `tests/test.sh` in the verifier image. Oracle and nop ran as full trials
of the open-source task runner (version 0.25, Docker back end), with no exception in either
result. The controls were scored by mounting their output read-only at `/root/results`
(`authoring/score_docker.sh`; the oracle and an empty folder give 1 and 0 there as well). Outputs are in `authoring/calibration/outputs/`.

| Run | Method | Reward | Failing checks and reason |
|---|---|---|---|
| oracle (task-runner trial) | `solution/solve.py` | **1** | none (design L = 0.6144 m, P = 99.5 % of best) |
| nop (task-runner trial) | no output | **0** | all five: missing artifacts |
| c1 equilibrium theory | isotherm-only fit, ideal shock | **0** | constants (k), times (+20 %), front (-24 mm z50, zero width), limits (peak 0.597) |
| c2 lab-temperature isotherm | correct fit, plant at 298.15 K isotherm | **0** | times (+26 %), front (-69 mm), limits (peak 0.49) |
| c3 coarse grid, 20 cells upwind | first-order upwind, 20 cells per column | **0** | constants (K_ref +4.8 %, k +8.1 %), t05 (-4.5 %), z50 (-5.1 mm), productivity (90.2 %) |
| c3 coarse grid, 50 cells upwind | same, 50 cells | **0** | k (+3.1 %), t05 (-1.8 %), width (+11.3 mm), productivity (95.8 %) |
| c4 clean-bed design | correct fit and prediction, heel ignored | **0** | limits (peak 0.125, average 0.0196) |
| independent correct method | `authoring/controls/independent_method.py` | **1** | none (design L = 0.6174 m, P = 99.0 % of best) |
| info: 100 cells upwind | first-order upwind, 100 cells per column | 1 | none (t05 -0.9 %, k +1.5 %, P = 97.6 %) |

The independent method was written separately from `solve.py`. It uses interleaved physical
states, a Koren-limited third-order upwind-biased TVD convection scheme, a ghost-cell Danckwerts
inlet and a c_N outlet, 0.4 mm and 1 mm cells, LSODA with a banded finite-difference Jacobian,
Simpson quadrature for the average, Levenberg-Marquardt on linearly scaled parameters, and a
scan-then-bisect design search.

Verifier hardening (`authoring/calibration/hardening.py`, all as intended): no output, NaN,
number as string, boolean, extra key, duplicate key and symlinked artifact all score 0. The best
design exactly on the bound scores 1, 1e-6 m shorter scores 0, a step one ulp short of t_R scores
0, a longer-than-needed step that still meets the limits scores 1, and a step long enough to break
the limits or a bed above 1.20 m scores 0.

## Runtime

- Reference solution: 41 s in the oracle trial (2 CPUs); 38 s locally. Budget 15 min.
- Verifier: hash check < 0.1 s plus pytest 0.8 s (one plant step simulation of about 0.6 s on
  1 CPU, plus imports); 2 to 5 s per scored folder including container start, and 22 s for the
  whole verifier phase of the oracle trial. The sum of verifier work is under 5 s, so the
  600 s timeout leaves a margin of more than 100 times.
- Author side: `make_truth.py` 2.4 min, `sensitivity.py` 6 min, each control 0.5 to 2 min.

## Reproducibility

- Images: `python:3.11.9-slim-bookworm@sha256:8fb0...c317`; agent image numpy 1.26.4 and
  scipy 1.13.0; verifier image adds pytest 8.4.1, pytest-json-ctrf 0.3.5, iniconfig 2.3.1,
  packaging 26.3, pluggy 1.6.0 and pygments 2.21.0. Thread counts are fixed by environment variables.
- Seeds: isotherm noise 20261126, breakthrough noise 7311 (`authoring/make_data.py`; breakthrough
  data generated on a 0.25 mm grid).
- Regenerate: `python authoring/make_data.py`, then `python authoring/make_truth.py` (writes
  `tests/truth/constants.json`, `expected.json` and `SHA256SUMS.txt`, the manifest of the truth
  files and `tests/plant.py`), then `python authoring/sensitivity.py`. Run the controls in
  `authoring/controls/` and score them with `authoring/score_docker.sh <output dirs>` or
  `authoring/score_local.sh <dir> <python>`.
