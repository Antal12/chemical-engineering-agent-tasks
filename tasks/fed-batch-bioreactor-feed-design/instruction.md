# Fed-batch bioreactor: identify the kinetics, predict a run, design the feed

An aerobic microorganism grows on a sugar in a stirred-tank bioreactor and secretes a product.
Growth is slowed by high sugar concentrations (substrate inhibition), and at high cell density the
oxygen supply of the tank limits how fast the cells can be fed. Lab data are in `/root/data/`.

Your job has three parts:

1. Identify five unknown kinetic constants from the lab data, using the convention stated below.
2. Predict a validation fed-batch run.
3. Design the feed-rate profile of a production fed-batch that makes as much product as possible
   while keeping dissolved oxygen, volume and residual sugar within limits.

## Model

States: biomass `X` (g/L), sugar `S` (g/L), product `P` (g/L), dissolved oxygen `C` (mg O2/L),
liquid volume `V` (L). Time `t` is in hours.

Oxygen factor and specific growth rate (Haldane kinetics, with substrate inhibition):

$$
g(C) = \frac{C}{K_O + C}, \qquad
\mu = \mu_{max}\,\frac{S}{K_s + S + S^2/K_i}\,g(C)
$$

Activity factor of the non-growth terms (maintenance and non-growth product formation):

$$
\sigma = \frac{S}{K_m + S}\,g(C)
$$

Specific product formation (Luedeking-Piret), sugar uptake and oxygen uptake rates:

$$
q_P = \alpha\,\mu + \beta\,\sigma
$$

$$
q_S = \frac{\mu}{Y_{xs}} + \frac{q_P}{Y_{ps}} + m_s\,\sigma
$$

$$
q_O = \frac{\mu}{Y_{xo}} + m_o\,\sigma
$$

Units: `mu` in 1/h, `q_P` and `q_S` in g per g biomass per h, `q_O` in g O2 per g biomass per h.
In all rate expressions use `max(S, 0)` and `max(C, 0)`.

Stirred tank with a feed of sugar solution at concentration `S_F` and flow `F(t)` (L/h). The
feed contains no biomass, no product and no dissolved oxygen. With the dilution rate `D = F/V`:

$$
\frac{dX}{dt} = \mu X - D X
$$

$$
\frac{dS}{dt} = -q_S X + D\,(S_F - S)
$$

$$
\frac{dP}{dt} = q_P X - D P
$$

$$
\frac{dC}{dt} = k_La\,(C^* - C) - 1000\,q_O X - D C
$$

$$
\frac{dV}{dt} = F
$$

The factor 1000 converts g O2/L to mg O2/L (X is in g/L). The system is stiff (oxygen transfer is
fast); use a stiff integrator with tight tolerances.

Given constants:

| Symbol | Value | Unit |
|---|---|---|
| `K_s` | 0.20 | g/L |
| `K_m` | 0.010 | g/L |
| `K_O` | 0.10 | mg/L |
| `Y_ps` | 0.55 | g product / g sugar |
| `m_s` | 0.022 | g sugar / (g biomass h) |
| `Y_xo` | 1.05 | g biomass / g O2 |
| `m_o` | 0.023 | g O2 / (g biomass h) |
| `C*` | 7.00 | mg/L (saturation with air) |

Unknown constants: `mu_max` (1/h), `K_i` (g/L), `Y_xs` (g biomass / g sugar), `alpha`
(g product / g biomass) and `beta` (g product / (g biomass h)).

## Lab data (`/root/data/`)

- `batch_runs.csv` and `batch_conditions.json`: five batch runs (B1 to B5) at different initial
  sugar concentrations, in small reactors whose dissolved oxygen was held at `C_held = 2.80 mg/L`
  by an oxygen-enriched gas cascade. For these runs use `C = C_held` in `g(C)` and `sigma` (do not
  solve the oxygen balance); there is no feed and the volume is constant. The initial values
  `X0`, `S0`, `P0` in `batch_conditions.json` are exact. Samples are hourly from t = 1 h. Each row
  gives the measured X, S, P and their standard uncertainties `sigma_X`, `sigma_S`, `sigma_P`
  (computed as 0.03 + 0.03 X, 0.05 + 0.02 S, 0.02 + 0.02 P from the measured values). Values
  that came out below zero were reported as 0.
- `do_trace.csv` and `do_trace_conditions.json`: one batch run in the stirred tank with air, no
  feed and a fixed `kLa`, started at t = 0 from the stated initial state (`C0 = C*`). The
  dissolved-oxygen probe was logged every 0.05 h from 1.5 h to 5.5 h; its standard uncertainty is
  `sigma_C_mg_per_L`. Simulate this run with the full model above (all five states).
- `validation_run.json`: the validation fed-batch (Part 2).
- `design_spec.json`: the production design problem (Part 3).

## Identification convention

The five unknown constants are defined as the minimiser of

$$
J = \sum_{\text{batch rows}} \left[\left(\frac{X_m - \hat X}{\sigma_X}\right)^2
  + \left(\frac{S_m - \hat S}{\sigma_S}\right)^2
  + \left(\frac{P_m - \hat P}{\sigma_P}\right)^2\right]
  + \sum_{\text{DO samples}} \left(\frac{C_m - \hat C}{\sigma_C}\right)^2
$$

where the subscript m marks a measured value, a hat marks the model value at the sample time
(simulated from the stated initial conditions of that run), and the divisors are the stated
uncertainties. Use every row of `batch_runs.csv` (84 rows, including the S values reported as 0)
and every DO sample (81 values). The minimiser is unique; report it.

## Part 2: validation run

`validation_run.json` gives a fed-batch in the stirred tank (fixed `kLa`, feed sugar `S_F`,
initial state, and a piecewise-constant feed whose segments run back to back from t = 0). With
your constants, predict at the final time (24 h) the values of X, S, P and V, and the minimum of
`C(t)` over 0 <= t <= 24 h together with the time at which it occurs (locate it to better than
0.01 h).

## Part 3: production feed design

`design_spec.json` gives the production run: initial state, feed sugar `S_F = 500 g/L`,
final time 30 h, and agitation and aeration at their maximum for the whole run, so
`kLa = kLa_max = 360 1/h`. Choose a piecewise-constant feed profile with at most 6 segments. Each
segment has a duration greater than 0; the durations must add up to 30 h (within 1e-6 h); each
feed rate must lie in [0, 0.040] L/h. The run must satisfy, with the model at the convention
constants:

- dissolved oxygen `C(t) >= 1.40 mg/L` (20 % of saturation) at every instant of 0 <= t <= 30 h;
- volume never above `V_max = 2.00 L` (the volume only grows, so this means
  `V0 + sum(F_i * d_i) <= 2.00 L`, computed exactly);
- residual sugar `S(30 h) <= 0.50 g/L`.

Maximise the total product `P(30 h) * V(30 h)` (grams). The total product must be at least 98.5 %
of the best value known for this design problem.

The profile is re-simulated with the model above at the convention constants (stiff integrator,
relative tolerance 1e-9, segment by segment, with `C` checked densely over the whole run) and each
limit is applied exactly to that simulation. Keep a small safety margin (about 0.3 % on the
oxygen limit is enough).

## Required output

Write two JSON files (plain JSON numbers only; no NaN or Infinity; no extra or missing keys).

`/root/results/predictions.json`:

```json
{
  "constants": {
    "mu_max_per_h": 0.0,
    "K_i_g_per_L": 0.0,
    "Y_xs_g_per_g": 0.0,
    "alpha_g_per_g": 0.0,
    "beta_g_per_g_h": 0.0
  },
  "validation_run": {
    "X_final_g_per_L": 0.0,
    "S_final_g_per_L": 0.0,
    "P_final_g_per_L": 0.0,
    "V_final_L": 0.0,
    "DO_min_mg_per_L": 0.0,
    "t_DO_min_h": 0.0
  }
}
```

`/root/results/feed_profile.json` (1 to 6 segments, in time order from t = 0):

```json
{
  "segments": [
    {"duration_h": 0.0, "feed_L_per_h": 0.0}
  ]
}
```

## Accuracy required

- Each constant within 1 % (relative) of the convention minimiser.
- Validation run: X within 1 %, S within 2 %, P within 1.5 % (relative); V within 0.001 L; the
  DO minimum within 0.03 mg/L and its time within 0.03 h.
- Feed profile: every limit above met exactly, and `P(30 h) * V(30 h)` at least 98.5 % of the
  best-known value.

You have 7200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
