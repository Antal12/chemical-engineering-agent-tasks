# Fixed-bed catalyst deactivation campaign

A gas-phase fixed-bed reactor converts A to B over a solid catalyst that slowly cokes. The coke
forms from A itself (parallel fouling), so the catalyst near the bed inlet, where A is most
concentrated, loses activity first and a deactivation front moves down the bed over months on
stream. Operators make up for the lost activity by raising the bed temperature, but a hotter bed
also cokes faster.

You have laboratory deactivation data. Identify the kinetic constants, predict the industrial bed
under a given operating plan, and design a temperature-on-stream program that keeps the conversion
on target for as long as possible.

## Model

The reaction A → B is irreversible, first order in A, and equimolar, so the gas flow does not
change along the bed. The bed is isothermal: its temperature T(t) is the same everywhere in the bed
and changes only on the time-on-stream scale (days). The pressure drop is negligible. The gas is
in plug flow and pseudo-steady: at every instant it sees the current activity profile a(z, t) and
the current temperature. The rate per kg of catalyst is k(T) a C_A.

$$
u\,\frac{\partial C_A}{\partial z} = -\rho_b\, k(T)\, a(z,t)\, C_A,
\qquad C_A(0,t) = C_{A0}(t) = \frac{y_A P}{R\,T(t)},
\qquad u = \frac{F\,R\,T(t)}{P\,A_c}
$$

$$
\frac{\partial a}{\partial t} = -k_d(T)\,\frac{C_A(z,t)}{C_{\mathrm{ref}}}\,a^{d},
\qquad a(z,0) = 1
$$

$$
k(T) = k_{\mathrm{ref}}\exp\!\left[-\frac{E}{R}\left(\frac{1}{T}-\frac{1}{T_{\mathrm{ref}}}\right)\right],
\qquad
k_d(T) = k_{d,\mathrm{ref}}\exp\!\left[-\frac{E_d}{R}\left(\frac{1}{T}-\frac{1}{T_{\mathrm{ref}}}\right)\right]
$$

$$
X(t) = 1 - \frac{C_A(L,t)}{C_{A0}(t)}
$$

- z is the distance from the bed inlet (0 ≤ z ≤ L), t is the time on stream in days.
- k in m³/(kg s), C_A in mol/m³, u (superficial velocity) in m/s, k_d in 1/day.
- F is the total molar feed (mol/s), P the pressure (Pa), y_A the feed mole fraction of A,
  A_c the bed cross-section (m²), ρ_b the bulk density (kg/m³). Both u and C_A0 follow the
  ideal-gas law at the current bed temperature.
- Note that ρ_b L / u = W P / (F R T) with W = ρ_b A_c L the catalyst mass; for the laboratory
  bed use its catalyst mass W directly.
- Given: R = 8.314462618 J/(mol K), T_ref = 650 K, C_ref = 10 mol/m³.
- Five constants are unknown: k_ref, E, k_d,ref, E_d and the deactivation order d.

## Laboratory data (`/root/data/`)

- `lab_runs.csv`: one row per run with `run_id`, `kind`, `T_K`, `P_bar`, `y_A_feed`,
  `F_total_umol_s` (total molar feed, µmol/s) and `W_cat_g` (catalyst mass, g). There are 8
  deactivation runs (4 temperatures × 2 feed mole fractions) and 6 initial-activity runs (each a
  fresh catalyst charge sampled once, 1 h after the start).
- `lab_conversion.csv`: `run_id`, `t_day` (time on stream, days), `X_A` (measured exit
  conversion) and `sigma_X` (stated standard uncertainty of that measurement: 0.004 for the
  deactivation runs, 0.003 for the initial-activity runs; independent Gaussian errors).

Every laboratory run starts with fresh catalyst (a = 1) at t = 0 and is held at its constant
temperature. The laboratory bed obeys the same model as the industrial bed.

## Identification convention

The constants θ = (k_ref, E, k_d,ref, E_d, d) are defined as the minimiser of

$$
S(\theta) = \sum_{i=1}^{414}\left(\frac{X_i - X^{\mathrm{model}}(\theta;\ \mathrm{run}_i,\ t_i)}{\sigma_i}\right)^{2}
$$

over all 414 rows of `lab_conversion.csv`, where X_i, t_i and σ_i are the values in the row
(times exactly as written in the file) and X^model is the exact solution of the model above for
that row's run conditions, with k_ref > 0, k_d,ref > 0 and 1 ≤ d ≤ 3 (the minimiser lies inside
these bounds).

## Industrial bed (`/root/data/industrial_bed.json`)

| item | value |
|---|---|
| bed length L | 5.5 m |
| bed diameter | 2.8 m |
| catalyst bulk density ρ_b | 720 kg/m³ |
| total molar feed F | 260 mol/s |
| pressure P | 10 bar |
| feed mole fraction y_A | 0.35 |

The catalyst is fresh (a = 1 everywhere) at t = 0.

## Part 1: constants and predictions

Operating plan: T = 645 K from day 0 to day 90, then a linear ramp to 675 K at day 270, then
675 K until day 300 (piecewise linear through (0, 645), (90, 645), (270, 675), (300, 675)).

Report the five constants, the exit conversion X at days 0, 90, 180, 270 and 300, and the activity
a at the bed inlet (z = 0), middle (z = L/2) and outlet (z = L) at day 300. Each value must agree
with the model at the convention constants within:

| quantity | allowed deviation |
|---|---|
| k_ref | 0.05 % (relative) |
| E | 70 J/mol |
| k_d,ref | 0.9 % (relative) |
| E_d | 900 J/mol |
| d | 0.05 |
| X at day 0, 90, 180, 270, 300 | 0.001, 0.001, 0.002, 0.006, 0.01 |
| a at inlet, middle, outlet (day 300) | 0.009, 0.01, 0.01 |

## Part 2: temperature-on-stream program

A program is a list of n points (t_i, T_i), 2 ≤ n ≤ 4, with t_0 = 0 and strictly increasing
times; T(t) is linear between consecutive points and the run ends at t_(n−1), the run length. For
the model at the convention constants, starting from fresh catalyst at t = 0, the program must
satisfy all of:

1. 630 K ≤ T_i ≤ 700 K at every point.
2. Ramp limit on every segment: |T_(i+1) − T_i| ≤ 0.30 · (t_(i+1) − t_i), with T in K and t in
   days, computed in double precision exactly as written.
3. X(t) ≥ 0.92 at every instant 0 ≤ t ≤ t_(n−1), not only at the points. The conversion is
   computed with an accurate numerical solution of the model (error in X below 1e-9), so keep a
   small margin for the numerical error of your own solution.
4. t_(n−1) ≤ 1000 days.
5. The run length t_(n−1) must be at least 99.0 % of the best run length known for this design
   problem (found by careful numerical optimisation of the same model and limits).

The limits are exact: a value on a bound is allowed, a value beyond it is not.

## Output files

`/root/results/predictions.json`:

```json
{
  "constants": {"k_ref_m3_per_kg_s": 0.0, "E_J_per_mol": 0.0, "kd_ref_per_day": 0.0,
                "Ed_J_per_mol": 0.0, "d": 0.0},
  "exit_conversion": {"t_0_day": 0.0, "t_90_day": 0.0, "t_180_day": 0.0, "t_270_day": 0.0,
                      "t_300_day": 0.0},
  "activity_at_300_day": {"inlet": 0.0, "middle": 0.0, "outlet": 0.0}
}
```

`/root/results/temperature_program.json`:

```json
{"time_day": [0.0, 0.0, 0.0, 0.0], "temperature_K": [0.0, 0.0, 0.0, 0.0]}
```

Use exactly these keys and plain JSON numbers (no strings, NaN or Infinity). The two lists in
`temperature_program.json` must have the same length (2 to 4). Constants are in SI units as named
(k_ref in m³/(kg s), E and E_d in J/mol, k_d,ref in 1/day).

Python 3.11 with numpy 1.26.4 and scipy 1.13.0 is installed; the machine has 2 CPUs.

You have 7200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
