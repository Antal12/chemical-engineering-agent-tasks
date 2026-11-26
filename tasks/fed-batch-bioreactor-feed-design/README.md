# Fed-batch bioreactor feed design (sample task)

## Summary

An aerobic microbial culture grows on a sugar in a stirred tank and secretes a product. The agent
gets a stated model (Haldane growth with substrate inhibition, Luedeking-Piret product formation,
maintenance, oxygen uptake and gas-liquid oxygen transfer, dilution by the feed) with five unknown
constants, noisy lab data, and three jobs:

1. identify `mu_max`, `K_i`, `Y_xs`, `alpha`, `beta` by a stated weighted-least-squares convention;
2. predict a validation fed-batch run (final X, S, P, V and the value and time of the
   dissolved-oxygen minimum);
3. design a production feed profile (at most 6 piecewise-constant segments, fixed final time,
   pump range) that maximises total product `P*V` while dissolved oxygen stays at or above 20 %
   of saturation at every instant with `kLa` at its maximum, the volume stays below `V_max`, and
   the residual sugar at the end is small.

The checks re-simulate the submitted feed profile in a stiff plant model at the convention
constants and apply every limit exactly. The reward is binary.

## What the agent must do

- Read `/root/data/` (5 batch runs at 5 to 130 g/L initial sugar with DO held at 2.80 mg/L, one
  dissolved-oxygen trace of a stirred-tank batch, the validation run, the design problem).
- Implement the stiff 5-state model and fit the five constants with the exact convention
  (all 84 batch rows and 81 DO samples, divisors = stated uncertainties, exact initial values).
- Simulate the validation run and locate its DO minimum.
- Recognise that the oxygen-transfer limit, not the sugar supply, sets how fast the culture can be
  fed, and build a rising, oxygen-limited feed profile whose switching times are optimised.
- Write `/root/results/predictions.json` and `/root/results/feed_profile.json`.

## Physics basis

| Law or constant | Value in the task | Typical range | Why it is realistic |
|---|---|---|---|
| Haldane growth `mu = mu_max S/(K_s+S+S^2/K_i) g(C)` | `mu_max` = 0.580 1/h (convention), `K_i` = 42.1 g/L | `mu_max` 0.3 to 0.8 1/h for bacteria and yeasts on glucose; `K_i` 20 to 150 g/L | growth is fastest at `S_opt = sqrt(K_s K_i)` = 2.9 g/L and falls to 0.14 1/h at 130 g/L, as seen in the high-sugar batch runs |
| `K_s` (given) | 0.20 g/L | 0.01 to 0.5 g/L (lumped) | sugar-limited fed-batch keeps S near 0.01 to 0.05 g/L |
| Non-growth factor `sigma = S/(K_m+S) g(C)`, `K_m` (given) | 0.010 g/L | maintenance has a higher sugar affinity than growth | keeps non-growth uptake active at the low S of a fed-batch and makes all rates vanish at S = 0 |
| Oxygen factor `g(C) = C/(K_O+C)`, `K_O` (given) | 0.10 mg/L | 0.05 to 0.5 mg/L | growth stalls as DO approaches zero |
| Biomass yield `Y_xs` | 0.471 g/g (convention) | 0.40 to 0.55 g/g aerobic on glucose | |
| Luedeking-Piret `q_P = alpha mu + beta sigma` | `alpha` = 0.308 g/g, `beta` = 0.0376 g/(g h) (convention) | `alpha` 0.1 to 2 g/g, `beta` 0.01 to 0.2 g/(g h) for secreted metabolites | product is partly growth-associated, partly made by resting cells |
| Product yield on sugar `Y_ps` (given) | 0.55 g/g | 0.3 to 0.9 g/g | |
| Sugar maintenance `m_s` (given) | 0.022 g/(g h) | 0.01 to 0.08 g/(g h) | |
| Oxygen yield `Y_xo` (given) | 1.05 g/g | 0.8 to 1.5 g biomass per g O2 on glucose | gives a specific O2 uptake of about 16 mmol/(g h) at the top growth rate |
| Oxygen maintenance `m_o` (given) | 0.023 g/(g h) | about 1.07 m_s (full oxidation of maintenance sugar) | consistent with `m_s` |
| Oxygen transfer `kLa (C* - C)`, `C*` | `C*` = 7.00 mg/L; `kLa_max` = 360 1/h; 200 and 250 1/h in the data and validation runs | `C*` 6.5 to 7.5 mg/L at 30 to 37 C with air; lab stirred tanks 100 to 600 1/h | at the 1.40 mg/L DO limit the maximum transfer rate is 2.0 g/(L h) = 63 mmol/(L h), typical of air-sparged lab vessels |
| Feed `S_F`, pump range, `V0`, `V_max`, `t_f` | 500 g/L, 0 to 0.040 L/h, 1.5 L, 2.0 L, 30 h | concentrated glucose feeds 400 to 700 g/L | 2.5 L vessel with 1.5 L start volume |
| DO limit | 1.40 mg/L (20 % of saturation) | common DO set-points 20 to 40 % | below it a real culture shifts to overflow metabolism |

Measurement uncertainties (seeded Gaussian noise, `make_data.py`): biomass 0.03 + 0.03 X g/L,
sugar 0.05 + 0.02 S g/L, product 0.02 + 0.02 P g/L, DO probe 0.05 mg/L. The sigma columns are
computed from the measured values (not the noise-free ones), so they leak nothing.

The data were generated with `mu_max` = 0.58, `K_i` = 42, `Y_xs` = 0.47, `alpha` = 0.30,
`beta` = 0.040 (authoring only). The scored values are the convention minimiser, not these.

## Identification convention and why it is needed

The instruction defines the constants as the minimiser of

`J = sum over batch rows [((X_m - X)/sigma_X)^2 + ((S_m - S)/sigma_S)^2 + ((P_m - P)/sigma_P)^2] + sum over DO samples ((C_m - C)/sigma_C)^2`

with exact initial conditions and the stated divisors. The truth (`tests/truth/constants.json`) is
that minimiser computed with `tests/plant.py` (LSODA, rtol 1e-9) from two far-apart starts; they
agree to 4.4e-7 relative, `J` = 339.47 for 333 residuals (chi-square per degree of freedom 1.03).
An independently written fit (BDF with analytic Jacobian, damped Gauss-Newton on log-parameters,
graphical start values) lands on the same point to 1e-7.

The convention is needed because `alpha` and `beta` are separated only by how growth rate varies
between runs (the inhibited high-sugar runs grow 3 to 4 times slower), so their noise uncertainty
is 1.8 % and 3.8 % (Gauss-Newton, `authoring/fed-batch-bioreactor-feed-design/logs/tolerance_basis.json`); other reasonable objectives give
other answers: unweighted least squares moves `beta` to 0 and `alpha` by +41 %; leaving out the DO
trace moves `Y_xs` by +1.5 %, `alpha` by -2.1 % and `beta` by +2.0 %.

## Tolerances and design limits (measured basis)

| Quantity | Tolerance | Basis |
|---|---|---|
| Each constant | 1 % relative | numerical spread < 4e-5 (two starts < 4.4e-7; coarse integrator rtol 1e-6 < 3.8e-5), so > 200x margin; any of the wrong objectives above moves at least one constant by > 1.5 % |
| Validation X(24 h) | 1 % | 1-sigma noise propagation 0.46 % |
| Validation S(24 h) | 2 % | 0.43 % |
| Validation P(24 h) | 1.5 % | 0.74 % |
| Validation V(24 h) | 0.001 L | exact sum of the feed |
| DO minimum value | 0.03 mg/L | 0.012 mg/L |
| DO minimum time | 0.03 h | 0.0017 h; the minimum sits at the depletion of the initial sugar (4.94 h) |
| DO limit | C >= 1.40 mg/L at every instant | solver steps + 200 points per hour + bounded refinement of the minimum |
| Volume | V0 + sum(F_i d_i) <= 2.0 L | exact (math.fsum) |
| Residual sugar | S(30 h) <= 0.50 g/L | |
| Product | P*V >= 98.5 % of 48.12 g | correct optimised designs reach 99.85 to 99.88 %, a hand-split DO-tracking start 99.3 % (calibration) |

Numerical spread between correct methods is 1e-7 to 1e-4 of each prediction, far inside every
tolerance. The best-known design value comes from 19 SLSQP starts (DO-tracking and random starts) at
the convention constants; four independent starts agree on 48.1235 g, made exactly feasible at
rtol 1e-9 by scaling the feeds by (1 - 1e-7).

## Why it is hard (structural traps, measured)

- **Oxygen transfer, not sugar, limits the feed.** At 20 % DO the tank can transfer 63 mmol
  O2/(L h); a culture growing at its top rate needs about 16 mmol/(g h), so above about 4 g/L
  biomass the feed must be throttled. Ignoring the DO limit (same optimiser, DO constraint
  dropped) feeds harder right after the batch phase: DO falls to 0.37 mg/L at 6.9 h and stays
  below the limit for 8.1 h.
- **Substrate inhibition.** A Monod model fitted to the same data cannot produce the slow growth of
  the high-sugar runs; the weighted fit compensates with an absurd yield (`Y_xs` = 0.058 g/g,
  chi-square 231 000 instead of 339). Its design over-feeds from t = 0 (0.016 L/h for the
  first 16.7 h): sugar piles up to 35 g/L, growth is inhibited, and later the culture is
  oxygen-starved (DO down to 0.015 mg/L, below the limit for 14.8 h); `P*V` is 84 % of the best
  and the validation predictions are off by about 80 %.
- **Textbook exponential feed at `mu_max`.** The feed outruns the culture's oxygen-limited uptake;
  sugar accumulates to 45 g/L (inhibition), DO stays below the limit for 18.2 h (minimum
  0.013 mg/L), the vessel is full at 20 h and `P*V` is 77 % of the best.
- **The feed must rise with the biomass, at the right times.** Under the oxygen limit the DO
  minimum of a constant-rate segment is right after its start, so each step-up must be placed and
  sized with the full dynamic model: DO-tracking with 1, 2, 3, 4, 5 equal feed segments reaches
  75, 88, 93, 96, 98.0 % of the best; optimised switching times reach 99.3 % or more.
- **The DO-minimum prediction.** The validation run has two candidate minima (batch depletion at
  4.94 h, 2.12 mg/L; the last feed step-up at 18.1 h, 2.40 mg/L). Wrong kinetics move the global
  minimum to the later one (unweighted fit: error 15 h; Monod: 19 h).

## Calibration (scored by the task's own checks)

Every row was scored with `tests/test_outputs.py` + `tests/decide.py` (the same files `test.sh`
runs); oracle and no-output rows were also run end to end with the open-source task runner
(version 0.25) in containers.

| Run | What it does | Reward | Measured reason |
|---|---|---|---|
| Oracle (`solution/solve.py`) | convention fit, LSODA predictions, DO-tracking + SLSQP design with 0.3 % DO margin | 1 | constants and predictions exact to < 1e-7; DO min 1.4042 mg/L, V 1.9971 L, `P*V` 48.05 g = 99.85 % |
| No output (nop) | writes nothing | 0 | result files missing |
| Wrong: Monod kinetics | same convention and design method with `K_i` -> infinity | 0 | constants off (Y_xs -88 %), predictions off (X -81 %, DO-min time +19 h); design: sugar to 35 g/L, DO 0.015 mg/L, `P*V` 84 % |
| Wrong: ignore oxygen limit | correct constants and predictions; design without the DO constraint | 0 | DO falls to 0.37 mg/L at 6.9 h (limit 1.40), below the limit for 8.1 h; `P*V` 100.9 % but infeasible |
| Wrong: textbook exponential feed | correct constants and predictions; exponential feed at `mu_max` from 5 h, capped at V_max | 0 | sugar to 45 g/L; DO 0.013 mg/L, below the limit for 18.2 h; `P*V` 77 % |
| Wrong: unweighted least squares | residuals not divided by the stated uncertainties; same design method | 0 | beta -100 %, alpha +41 %; predictions off (P -18 %, DO-min time +15 h); design `P*V` 89 % (and DO 1.3999 mg/L) |
| Shortcut: DO tracking on equal segments | correct constants; 5 h batch then 5 equal segments at the largest DO-feasible rate, no timing optimisation | 0 | all limits met, `P*V` 47.17 g = 98.0 % (< 98.5 %) |
| Correct, cautious: 0.5 % margins | reference design method with 0.5 % margin on DO and sugar | 1 | DO min 1.4070 mg/L, V 1.9980 L, `P*V` 48.07 g = 99.88 % |
| Independent correct method (`controls/independent_method.py`) | separately written model (BDF, analytic Jacobian), damped Gauss-Newton fit from graphical start values, event-based DO minimum, simplex search on switching times with bisection DO tracking | 1 | constants within 1.0e-7, predictions within 2.2e-8 (relative), DO min 1.4042 mg/L, `P*V` 48.05 g = 99.85 % |

The shortcut row is the one narrow margin in the table, by design: the product requirement is
there to demand a real optimisation of the six segments. Every correct optimisation found reaches
99.85 to 99.88 %, and even the unpolished DO-tracking start with hand-chosen 3:4:5:6:7 segment
lengths reaches 99.3 %, so the 1.5 % gap leaves at least 0.8 % of room for correct work. All rows
were also scored by `tests/test.sh` in the verifier image (container, no network) with the same
rewards.

## Runtime

- Reference solution: 3.0 min in the final task-runner oracle trial (2-CPU container; fit 6 s,
  predictions < 1 s, design 2.9 min); 3.5 min locally on one CPU of a loaded host. Budget: 15 min.
- Independent method: 8.9 min on one CPU (simplex-search design).
- Checks: pytest takes 0.4 s (two plant simulations at rtol 1e-9 plus JSON checks); the whole
  verifier phase in the task runner, container start included, took 20 s. The verifier timeout
  is 600 s, more than 25x the measured sum.

## Reproducibility

- Images pinned: `python:3.11.9-slim-bookworm@sha256:8fb0...c317`; agent image numpy 1.26.4,
  scipy 1.13.0; verifier image adds pytest 8.4.1, pytest-json-ctrf 0.3.5, iniconfig 2.3.1,
  packaging 26.3, pluggy 1.6.0, pygments 2.21.0.
- Data: `authoring/fed-batch-bioreactor-feed-design/make_data.py` (seed 20261126) writes
  `environment/data/`.
- Truth: `make_truth.py fit`, `make_truth.py predict`, `design_search.py 2`, `make_truth.py design`,
  `make_truth.py hashes` (in that order) write `tests/truth/` and `SHA256SUMS.txt`; tolerance basis
  from `calibrate_tolerances.py`; controls from `controls/run_controls.sh`,
  `controls/control_margin_design.py` and `controls/independent_method.py`; scoring with
  `score_local.py` and `measure.py` (results in `logs/calibration_measured.txt` and
  `logs/docker_scoring/`).
- `tests/truth/` exists only in the verifier image; the agent image receives `environment/data/`
  only. `test.sh` checks the SHA-256 of the truth files, the plant model and the check files
  before running.
