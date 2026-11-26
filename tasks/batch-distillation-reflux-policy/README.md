# batch-distillation-reflux-policy

## Summary

A batch rectifier (still pot + 8 sieve trays + total condenser) separates two fictional
solvents, A (normal boiling point 71.96 °C) and B (104.09 °C). The liquid follows the van Laar
model. Its relative volatility is 3.57 in dilute A but only 1.44 near pure A, so the top of the
column pinches. The agent must:

1. identify three withheld constants (van Laar A12 and A21, and one tray Murphree vapour
   efficiency E_MV) from noisy isobaric T-x-y data and one constant-reflux pilot batch, using a
   stated weighted least-squares convention;
2. predict a new constant-reflux batch (instantaneous distillate composition at five amounts
   collected, final still composition, average product composition, and the time at which the
   distillate falls to 0.90);
3. design a piecewise-constant reflux policy (at most 4 segments) for one product cut. The cut
   must meet an average purity of at least 0.95 and a recovery of A of at least 0.92, and its
   batch time must be within 3 % of the best-known minimum.

The verifier compares the predictions with the convention minimiser. It re-simulates the
policy in `tests/plant.py` at the convention constants and checks every limit exactly.

## What the agent must do

- Implement the bubble-point calculation, the quasi-steady stage-to-stage column (Murphree
  trays, operating line, total condenser) and the Rayleigh still balance exactly as stated.
- Fit (A12, A21, E_MV) jointly to 16 T-x-y points and 12 pilot distillate samples. Every pilot
  residual needs a full batch simulation.
- Solve a minimum-time optimal-control problem with 7 or 8 decision variables, purity and
  recovery constraints, and equipment limits. Then hand in a policy that stays feasible when it
  is re-simulated by someone else's model at the convention constants.

Outputs: `/root/results/predictions.json` (11 numbers) and `/root/results/reflux_policy.json`.

## Physics basis

| Item | Value in this task | Typical range | Why it is realistic |
|---|---|---|---|
| Antoine A: log10(P/kPa) = a − b/(T+c) | a = 6.0912, b = 1203.4, c = 222.6 (Tb 71.96 °C) | b 1000–1600, c 200–235 for C5–C8 organics | Same form and size as tabulated light solvents; invented values |
| Antoine B | a = 6.1764, b = 1342.5, c = 217.8 (Tb 104.09 °C) | as above | Ideal relative volatility 2.5–2.9, like many solvent pairs 30 K apart |
| van Laar A12 (withheld) | 0.3473 (γA∞ = 1.42) | 0.1–2 for non-associating pairs | Moderate positive deviation |
| van Laar A21 (withheld) | 0.6978 (γB∞ = 2.01) | 0.1–2 | Larger γB∞ gives a tangent pinch near pure A (α → 1.44) without an azeotrope |
| Relative volatility at 1 atm | 3.57 (x → 0) … 3.02 (x = 0.5) … 1.44 (x → 1) | — | Shape typical of mixtures with a near-tangent pinch at the light end |
| Murphree vapour efficiency E_MV (withheld) | 0.628, same on all 8 trays | 0.5–0.8 for sieve trays | Standard design value |
| Column | still = 1 equilibrium stage, 8 trays, total condenser | 5–20 trays for batch rectifiers | Typical multipurpose batch column |
| Constant molar overflow, negligible holdup, constant boil-up | stated | standard batch-rectifier short-cut | Textbook quasi-steady model (Rayleigh + stage-to-stage) |
| T-x-y data | 16 points, σT = 0.15 K, σy = 0.006 | dynamic still: 0.05–0.2 K, GC 0.002–0.01 | Seeded Gaussian noise; reduced chi-squared at the minimiser 1.006 |
| Pilot run | S0 = 25 kmol, x0 = 0.40, V = 10 kmol/h, R = 2, 12 samples, σxD = 0.004 | — | Distillate falls from 0.945 to 0.69 as the still is stripped |
| Production charge | S0 = 100 kmol, x0 = 0.45, V = 40 kmol/h | boil-up 0.2–1 h⁻¹ of charge | — |
| Product specification | purity ≥ 0.95, recovery ≥ 0.92 | — | Typical solvent-recovery cut |
| Equipment limits | 1 ≤ R ≤ 30, segment ≥ 0.25 h, still holdup ≥ 20 kmol | — | Reflux valve range, controller hold time, heating coil kept covered |

## Identification convention and why it is needed

The scored constants minimise

J = Σ_i [((T_i^model − T_i)/0.15)² + ((y_i^model − y_i)/0.006)²] + Σ_j ((x_D,j^model − x_D,j)/0.004)²

over 0 ≤ A12, A21 ≤ 3 and 0.05 ≤ E_MV ≤ 1. The divisors are the stated measurement
uncertainties. Without a stated convention, different but reasonable weightings (or fitting
the two data sets one after the other) give constants that differ by a fraction of their
standard error, and the scored truth would be ambiguous. With the convention, the truth is a
single number. It was computed with `tests/plant.py` from two starts, (0.1, 0.3, 0.9) and
(1.2, 1.4, 0.35), which agree to 1.5e-8: A12 = 0.347252, A21 = 0.697810, E_MV = 0.628118,
J = 41.259 for 44 residuals. The independent method (Nelder-Mead, top-down column) reaches the
same point to 5e-9. The generator values (0.34, 0.71, 0.61, in `authoring/make_data.py`) are
not used for scoring.

## Tolerances and design limits (measured basis)

The standard errors and the noise-propagated standard deviations come from the convention's
Jacobian (`authoring/calibration/tolerance_basis.json`).

| Quantity | Tolerance | Noise-propagated σ | Correct-method spread | Wrong-method miss |
|---|---|---|---|---|
| A12, A21, E_MV | 0.004, 0.012, 0.006 | se 0.0058, 0.0205, 0.0090 | < 1e-7 | E off by 0.078–0.37 |
| xD at Dc = 0, 6, 12, 18, 24 kmol | 0.0015 each | 0.0011–0.0019 | < 1e-6 | 0.040–0.17 at worst point |
| xS at 24 kmol | 0.0008 | 0.0006 | < 1e-6 | 0.0037–0.016 |
| average xD | 0.0015 | 0.0014 | < 1e-6 | 0.0086–0.037 |
| time to xD = 0.90 | 0.025 h | 0.018 h | < 1e-5 h | 0.086–0.97 h |

The tolerances are about one noise-propagated standard deviation. They admit any converged
implementation of the convention, and also the sequential-fit variant (at most 0.24 of a
tolerance). They reject the structural shortcuts by factors of 26 to 110.

Design limits are checked exactly in `plant.py` (DOP853, rtol 1e-10). A value on a limit is
accepted and the next double past it is rejected; this was checked for R = 1 and R = 30, the
0.25 h segment and the time limit. The time limit is 3 % above the best-known 4-segment time.

| Policy (correct model) | Batch time (h) | vs best-known |
|---|---|---|
| best single constant R (R = 4.831) | 6.3528 | +14.4 % |
| best 2 segments | 5.6610 | +1.9 % |
| best 3 segments | 5.5812 | +0.47 % |
| best 4 segments (best-known, `t_best_h`) | 5.5550 | 0 |
| best 8 segments (not allowed; near the continuous optimum) | 5.5305 | −0.44 % |
| oracle (margin 2e-6 on purity and recovery) | 5.5555 | +0.01 % |
| independent method (margin 5e-6) | 5.5561 | +0.02 % |
| sequential fit with a 1e-4 safety margin | 5.5748 | +0.36 % |

The 3 % gap therefore admits every correct optimiser found. A safety margin costs 0.019 h per
1e-4 on both purity and recovery, so margins up to about 8e-4 still fit. A single constant reflux ratio cannot reach it. With purity and recovery
both active, the total distillate (43.579 kmol) and the final still composition (0.0638) are
fixed. That makes the 4-segment problem well-posed and its optimum reproducible: all eight
starts in `solve.py` converge to the same time.

## Why it is hard (the trap)

The stated physics has two effects that a shortcut misses.

1. **The light-end pinch.** α falls from 3.57 to 1.44 across the composition range. An ideal
   liquid (Raoult, α 2.5–2.9 everywhere) or a single relative volatility fitted to the y-x data
   (α = 3.57, dominated by the dilute and middle points) is wrong at one end or the other.
   Because the pilot data are fitted, the tray efficiency absorbs the error (E = 0.55 for
   Raoult, 0.41 for constant α, against 0.628). The pilot run is then reproduced acceptably,
   but the model extrapolates wrongly to other reflux ratios and still compositions. Both
   models over-reflux the late part of the cut (last-segment R 12.5 and 10.4 against 7.9) and
   need 21 % and 12 % more time. Their predictions miss by 26 to 110 tolerances.
2. **Tray efficiency.** Treating the trays as ideal stages (E = 1, van Laar from the T-x-y data
   alone) overestimates the separation. The model believes the cut takes 3.14 h, but in the
   plant the policy gives purity 0.9199 and recovery 0.8908, below both specifications.

The optimisation is the third difficulty. The best constant reflux ratio is 14.4 % slower than
the best 4-segment policy. The objective surface is flat in how the distillate is split between
segments, so a naive SLSQP over (R_k, ΔD_k) with adaptive-step ODE gradients stops up to 1.7 %
above the optimum from generic starts (still inside the gap). The reference avoids this by
fixing the end point and using a smooth fixed-step surrogate.

## Calibration (scored by the real verifier)

Every row was scored by the verifier image built from `tests/Dockerfile` running
`tests/test.sh`: hash check, pytest with CTRF, `decide.py`. The container had no network and
the outputs were mounted read-only (`authoring/controls/score_all.py`,
`authoring/calibration/scores.json`). Oracle and nop were also run through Harbor 0.25 (below).

| Run | Method | Reward | Checks not met (reason) |
|---|---|---|---|
| oracle | `solution/solve.py` | **1** | none |
| nop | no output files | **0** | all 5 (missing files) |
| raoult | ideal liquid, E fitted to the pilot | **0** | constants, profile, end state (xD miss 0.17); batch time 6.734 h > 5.722 h |
| const_alpha | constant α = 3.57 fitted to y-x data, E = 0.41 | **0** | E_MV, profile (xD miss 0.040), end state; batch time 6.245 h > 5.722 h |
| ideal_trays | van Laar from T-x-y only, E = 1 | **0** | constants, profile, end state; plant purity 0.9199 < 0.95, recovery 0.8908 < 0.92 |
| const_reflux | correct model and constants, one constant R | **0** | batch time 6.353 h > 5.722 h (predictions all correct) |
| independent | `authoring/controls/independent_method.py` (separate code) | **1** | none |
| sequential (variant) | VLE fit, then E from the pilot alone; margin 2e-6 | 0 | plant purity 0.949990 < 0.95: its constants are 0.2 tolerance off, enough to break a policy designed with no margin |
| sequential_margin (variant) | as above with a 1e-4 safety margin | 1 | none (5.575 h, +0.36 %) |

The independent method shares no code with `solve.py` or `plant.py`. It uses a brentq bubble
point and a top-down tray-by-tray column solved from the condenser (xS as a function of xD,
inverted with adaptive splines). The Rayleigh balance is integrated with the still composition
as the variable (Gauss-Legendre). The fit uses Nelder-Mead, and the design uses differential
evolution over switch compositions with an exact per-R final solve.

## Runtime

| Step | Time |
|---|---|
| `solution/solve.py`, local (2 threads, busy 4-CPU host) | 54 s |
| `solution/solve.py`, Harbor oracle trial (agent phase, 2 CPUs) | 54 s |
| verifier checks alone (pytest, 5 checks incl. one policy simulation) | 0.4–0.7 s |
| verifier per run with container start (`score_all.py`, 1 CPU) | 3–5 s |
| Harbor verifier phase (separate container, start-up and artifact upload included) | 20–21 s |
| independent method | 340 s |
| `authoring/make_truth.py` (fit, propagation, 1/2/3/4/8-segment optima) | 250 s |

Verifier timeout: 900 s. The sum of the verifier's work (hash check under 1 s, pytest start-up
and the five checks under 1 s, one plant simulation of the policy included) is under 2 s, and
under 25 s with container start-up, so the margin is wide. Agent timeout: 7200 s; the
reference needs about 1 minute.

## Harbor validation (Harbor 0.25, docker environment)

| Agent | Reward | Exception | Agent phase | Verifier phase | Trial directory |
|---|---|---|---|---|---|
| oracle | 1.0 | none | 54 s | 21 s | `authoring/batch-distillation-reflux-policy/trials/oracle/` |
| nop | 0.0 | none | 0 s | 20 s | `authoring/batch-distillation-reflux-policy/trials/nop/` |

## Reproducibility

- Images: `python:3.11.9-slim-bookworm@sha256:8fb099199b9f2d70342674bd9dbccd3ed03a258f26bbd1d556822c6dfc60c317`. The agent image has numpy 1.26.4 and
  scipy 1.13.0. The verifier image has pytest 8.4.1, pytest-json-ctrf 0.3.5, iniconfig 2.3.1,
  packaging 26.3, pluggy 1.6.0, pygments 2.21.0, numpy 1.26.4 and scipy 1.13.0. The truth
  exists only under `tests/truth/`; `truth/SHA256SUMS.txt` covers the truth files,
  `plant.py`, `test_outputs.py` and `decide.py`.
- Data: `python authoring/make_data.py tasks/batch-distillation-reflux-policy` (seeds 20261126
  for T-x-y and 7310 for the pilot run; generator constants 0.34, 0.71, 0.61).
- Truth: `python authoring/make_truth.py tasks/batch-distillation-reflux-policy`. This writes
  `truth/constants.json`, `truth/expected.json`, `truth/SHA256SUMS.txt` and
  `authoring/calibration/tolerance_basis.json`. After editing `test_outputs.py` or
  `decide.py`, run it again with `--sums-only`.
- Controls: `python authoring/controls/wrong_methods.py <raoult|const_alpha|ideal_trays|const_reflux|sequential> <out> <pkg> [margin]`,
  `python authoring/controls/independent_method.py <out> <pkg>/environment/data`, then
  `python authoring/controls/score_all.py <pkg> authoring/calibration <names…>`.
