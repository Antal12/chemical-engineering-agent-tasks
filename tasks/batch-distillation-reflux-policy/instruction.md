# Batch rectifier: identify the column, predict a batch, design a reflux policy

A batch rectifier separates a binary mixture of two solvents, **A** (the lighter one) and **B**.
The liquid phase is non-ideal. You have isobaric T-x-y data and one pilot batch run made in the
same column. Your job:

1. identify three unknown constants (two van Laar constants and the tray efficiency) with the
   exact convention below;
2. predict a constant-reflux batch;
3. design a reflux-ratio policy that makes one product cut in the minimum batch time while
   meeting purity, recovery and equipment limits.

Python 3.11 with numpy 1.26.4 and scipy 1.13.0 is installed. The data are in `/root/data/`.
Write your results to `/root/results/`.

## The model

All mole fractions are of component A. The column pressure is $P = 101.325$ kPa everywhere.

**Vapour pressure** (Antoine, base-10 logarithm, $T$ in degrees Celsius):

$$\log_{10}\left(\frac{P_i^{sat}}{\text{kPa}}\right) = a_i - \frac{b_i}{T + c_i}$$

| component | $a_i$  | $b_i$  | $c_i$ |
|-----------|--------|--------|-------|
| A         | 6.0912 | 1203.4 | 222.6 |
| B         | 6.1764 | 1342.5 | 217.8 |

**Liquid activity coefficients** (van Laar, with $x_B = 1 - x_A$; the constants $A_{12}$ and
$A_{21}$ do not depend on temperature and are unknown):

$$\ln\gamma_A = A_{12}\left(\frac{A_{21}\,x_B}{A_{12}\,x_A + A_{21}\,x_B}\right)^2,\qquad
\ln\gamma_B = A_{21}\left(\frac{A_{12}\,x_A}{A_{12}\,x_A + A_{21}\,x_B}\right)^2$$

**Vapour-liquid equilibrium** (ideal vapour, modified Raoult law). The bubble temperature $T$ of
a liquid $x$ solves the first equation; the equilibrium vapour $y^*(x)$ follows from the second:

$$x\,\gamma_A P_A^{sat}(T) + (1-x)\,\gamma_B P_B^{sat}(T) = P,\qquad
y^*(x) = \frac{x\,\gamma_A P_A^{sat}(T)}{P}$$

**Column.** The still pot is one equilibrium stage. Above it are $N = 8$ trays, numbered
$n = 1$ (top) to $n = 8$ (bottom), each with the same Murphree vapour efficiency $E_{MV}$
(unknown). A total condenser returns the reflux as saturated liquid. Constant molar overflow,
negligible holdup on the trays and in the condenser, and a constant boil-up rate $V$ (kmol/h)
from the still. The reflux ratio is $R = L/D$, so the distillate rate is $V/(R+1)$.

The column is quasi-steady: at every instant the distillate composition $x_D$ follows from the
current still composition $x_S$ and reflux ratio $R$ through the stage-to-stage equations
($y_n$ is the vapour leaving tray $n$, $x_n$ the liquid leaving tray $n$, $y_9$ the vapour
leaving the still):

$$y_9 = y^*(x_S)$$

$$y_{n+1} = \frac{R}{R+1}\,x_n + \frac{x_D}{R+1}\qquad (n = 1,\dots,8)$$

$$y_n = y_{n+1} + E_{MV}\left[\,y^*(x_n) - y_{n+1}\right]\qquad (n = 1,\dots,8)$$

$$y_1 = x_D$$

These equations fix $x_D$ uniquely for given $x_S$ and $R$.

**Still (Rayleigh balance).** With still holdup $S$ (kmol), time $t$ (h) and $D_c$ the amount
of distillate collected since the start (kmol, $S = S_0 - D_c$):

$$\frac{dS}{dt} = -\frac{V}{R+1},\qquad \frac{d(S\,x_S)}{dt} = -\frac{V}{R+1}\,x_D$$

or, equivalently, $\dfrac{dx_S}{dD_c} = -\dfrac{x_D - x_S}{S_0 - D_c}$ and
$\dfrac{dt}{dD_c} = \dfrac{R+1}{V}$.

At $t = 0$ the column is already at its quasi-steady state for the charge composition $x_0$ and
the first reflux ratio, and distillate withdrawal starts (no start-up period). The average
composition and the recovery of A of the distillate collected up to a given moment are

$$\bar{x}_D = \frac{S_0 x_0 - S x_S}{D_c},\qquad \text{recovery} = \frac{S_0 x_0 - S x_S}{S_0 x_0}$$

## Data

`/root/data/vle_txy.csv` has 16 isobaric points at 101.325 kPa with columns `x_A` (liquid, exact),
`T_degC` (bubble temperature, standard uncertainty 0.15 K) and `y_A` (vapour, standard
uncertainty 0.006). Errors are independent and Gaussian.

`/root/data/pilot_run.csv` is a constant-reflux batch run in this column: charge $S_0 = 25.0$
kmol at $x_0 = 0.40$, boil-up $V = 10.0$ kmol/h, $R = 2.0$ from $t = 0$. Columns:
`distillate_collected_kmol` ($D_c$, exact), `time_h` ($= D_c (R+1)/V$, exact) and `xD_A`
(instantaneous distillate composition at that moment, standard uncertainty 0.004, independent
Gaussian errors).

## Identification convention

Use the values of $A_{12}$, $A_{21}$ and $E_{MV}$ that minimise

$$J = \sum_{i=1}^{16}\left[\left(\frac{T_i^{model} - T_i}{0.15}\right)^2
+ \left(\frac{y_i^{model} - y_i}{0.006}\right)^2\right]
+ \sum_{j=1}^{12}\left(\frac{x_{D,j}^{model} - x_{D,j}}{0.004}\right)^2$$

where $T_i^{model}$ and $y_i^{model}$ are the bubble temperature and $y^*$ at the measured
$x_i$, and $x_{D,j}^{model}$ is the instantaneous distillate composition of the model pilot run
at the measured $D_{c,j}$. Search within $0 \le A_{12} \le 3$, $0 \le A_{21} \le 3$,
$0.05 \le E_{MV} \le 1$. Use this minimiser for every result below.

## Part 1: constant-reflux prediction

Charge $S_0 = 80.0$ kmol at $x_0 = 0.35$, boil-up $V = 30.0$ kmol/h, constant $R = 3.5$, run
until $D_c = 24.0$ kmol. Report:

| key | quantity | allowed absolute error |
|-----|----------|------------------------|
| `A12`, `A21`, `E_MV` | identified constants | 0.004, 0.012, 0.006 |
| `xD_at_Dc_0`, `xD_at_Dc_6`, `xD_at_Dc_12`, `xD_at_Dc_18`, `xD_at_Dc_24` | instantaneous $x_D$ at $D_c$ = 0, 6, 12, 18, 24 kmol | 0.0015 each |
| `xS_end` | still composition at $D_c = 24$ kmol | 0.0008 |
| `xD_average` | average composition $\bar{x}_D$ of the 24 kmol collected | 0.0015 |
| `t_xD_090_h` | time (h from the start) at which the instantaneous $x_D$ first falls to 0.90 | 0.025 h |

The errors are measured against the values that the convention minimiser gives in the model
above.

## Part 2: reflux policy for one product cut

Charge $S_0 = 100.0$ kmol at $x_0 = 0.45$, boil-up $V = 40.0$ kmol/h. All distillate from
$t = 0$ until the stop time goes into one product receiver. The policy has 1 to 4 consecutive
segments with a constant reflux ratio in each. Segment $k$ runs from the end time of segment
$k-1$ (or from $t = 0$ for the first) to its own `end_time_h`; the stop time, which is the batch
time, is the `end_time_h` of the last segment.

The policy is checked by simulating it in the model above at the convention constants. Every
limit is exact, and a value exactly on a limit is accepted:

- $1.0 \le R \le 30.0$ in every segment;
- every segment lasts at least 0.25 h;
- still holdup at the stop $S \ge 20.0$ kmol;
- average composition of the product $\bar{x}_D \ge 0.95$;
- recovery of A in the product $\ge 0.92$;
- the batch time is at most 3 % above the minimum batch time that can be reached under these
  limits with at most four segments.

## Output files

`/root/results/predictions.json`: one JSON object with exactly the 11 keys listed in Part 1, each
a JSON number.

`/root/results/reflux_policy.json`: one JSON object with exactly one key, `segments`, a list of
1 to 4 objects in time order, each with exactly the keys `reflux_ratio` and `end_time_h` (JSON
numbers), for example

```json
{"segments": [{"reflux_ratio": 2.0, "end_time_h": 1.0}, {"reflux_ratio": 9.0, "end_time_h": 3.0}]}
```

Both files must be strict JSON: regular files (not links), numbers written as numbers (not
strings or booleans), no NaN or Infinity, no extra or missing keys.

You have 7200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
