# Solvent-vapour adsorber: identify the bed, predict the plant column, design a two-bed cycle

A warm process air stream carries a dilute aromatic solvent vapour. It will be cleaned in a
two-bed adsorber filled with activated-carbon granules: one bed adsorbs while the other is
steam-regenerated, then they swap. Lab data for the granules are in `/root/data/`. Use them to
identify four adsorption constants, predict a plant column at plant conditions, and choose the
bed length and the adsorption step time of the cycle.

## Data in `/root/data/`

- `isotherms.csv`: gravimetric equilibrium points at 288.15, 298.15 and 308.15 K. Columns:
  `T_K`, gas concentration `c_mol_per_m3` (take it as exact), loading `q_mol_per_kg`, and the
  standard uncertainty of the loading `sigma_q_mol_per_kg`.
- `breakthrough_lab.csv`: outlet fraction `y_out` = c_out/c_F of a clean lab column for run B1
  (u_s = 0.10 m/s) and run B2 (u_s = 0.25 m/s), sampled at `t_h` (hours after the feed
  starts), with standard uncertainty `sigma_y`. Small negative values are detector noise.
- `setup.json`: every property and condition below in machine-readable form.

## Column model

Isothermal fixed bed. c(z, t) is the solute concentration in the gas (mol per m3 of gas), q(z, t)
the loading of the adsorbent (mol per kg), z the distance from the feed end (m):

$$
\varepsilon \frac{\partial c}{\partial t} = -u_s \frac{\partial c}{\partial z}
+ \varepsilon D_L \frac{\partial^2 c}{\partial z^2} - \rho_b \frac{\partial q}{\partial t}
$$

$$
\frac{\partial q}{\partial t} = k_{LDF}\,\bigl(q^*(c, T) - q\bigr)
$$

$$
q^*(c, T) = \frac{q_{max}\,K(T)\,c}{1 + K(T)\,c}, \qquad
K(T) = K_{ref}\,\exp\!\left[\frac{-\Delta H_{ads}}{R}\left(\frac{1}{T} - \frac{1}{T_{ref}}\right)\right]
$$

$$
D_L = \frac{d_p\,v}{Pe_p}, \qquad v = \frac{u_s}{\varepsilon}, \qquad Pe_p = 2
$$

Danckwerts boundary conditions and the outlet concentration:

$$
z = 0:\;\; u_s c_F = u_s c - \varepsilon D_L \frac{\partial c}{\partial z}, \qquad
z = L:\;\; \frac{\partial c}{\partial z} = 0, \qquad c_{out}(t) = c(L, t)
$$

Initial state: c = 0 everywhere (solute-free gas) and a uniform loading q = q_0.

- u_s is the superficial gas velocity, T_ref = 298.15 K, R = 8.314462618 J/(mol K), and
  ΔH_ads < 0 (J/mol). q_max and k_LDF do not depend on temperature, velocity or concentration.
- Bed (lab and plant, same granules and packing): voidage ε = 0.40, bulk density
  ρ_b = 450 kg/m3, particle diameter d_p = 3.0 mm.
- Lab column: L = 0.100 m, inner diameter 30 mm, T = 298.15 K, c_F = 0.050 mol/m3, q_0 = 0.

Numerical convention: every model quantity means the grid-converged solution of these equations.
The reference numbers were computed with cell-centred finite volumes on a uniform 0.5 mm grid
(central differences, Danckwerts face fluxes) and a stiff BDF integrator at relative tolerance
1e-8; halving the cell size changes every reported quantity by less than 0.01 %. Your numbers
must be converged to the same standard.

## Identification convention

The four withheld constants θ = (q_max, K_ref, ΔH_ads, k_LDF) are defined as the minimiser of one
joint weighted least-squares objective over all 24 isotherm points and all 206 breakthrough
samples (no points dropped, no other weights):

$$
S(\theta) = \sum_{i \in \mathrm{iso}} \left(\frac{q_i - q^*(c_i, T_i; \theta)}{\sigma_{q,i}}\right)^2
+ \sum_{j \in \mathrm{B1,\,B2}} \left(\frac{y_j - c_{out}(t_j; \theta)/c_F}{\sigma_{y,j}}\right)^2
$$

where c_out(t_j; θ) is the model outlet of the lab column at that run's velocity.

## Plant conditions

T = 318.15 K (45 °C), u_s = 0.40 m/s, c_F = 0.100 mol/m3, same granules and packing as the lab.
The vessel inner diameter is 2.0 m.

### Part 1: prediction for a fresh plant column

Column length L = 0.80 m, clean bed (q_0 = 0). Report:

- `t05_h`, `t50_h`: the first times (h after the feed starts) at which c_out/c_F reaches 0.05
  and 0.50.
- The loading front at t = 4.0 h. Let q_F = q*(c_F, 318.15 K). Along the bed, q(z)/q_F falls from
  about 1 at the feed end to 0 further down. `z50_m` is the position (m) where q = 0.5 q_F, and
  `mtz_width_m` = z(q = 0.1 q_F) − z(q = 0.9 q_F), in m.

### Part 2: two-bed cycle design

Bed A adsorbs for a step of t_A hours while bed B is regenerated, then the beds swap. Every
adsorption step starts with a freshly regenerated bed: uniform residual loading
q_0 = q_res = 0.15 mol/kg and solute-free gas (c = 0). Choose the bed length L (m) and the step
time t_A (h) so that all of the following hold:

1. 0.10 m ≤ L ≤ 1.20 m and t_A ≤ 24 h.
2. Regeneration of a bed (steaming, drying, cooling) takes t_R = 2.0 h + 3.0 h/m × L and must be
   finished before the step of the other bed ends: t_A ≥ t_R, with t_R computed in double
   precision as `2.0 + 3.0 * L` (equality is allowed).
3. The outlet never exceeds the limit: c_out(t)/c_F ≤ 0.050 for every t in [0, t_A].
4. The step-averaged outlet meets the second limit:
   (1/t_A) ∫ from 0 to t_A of c_out(t)/c_F dt ≤ 0.014.

The objective is the adsorbent productivity, the feed volume treated per kg of adsorbent in both
beds per hour:

$$
P = \frac{3600\,u_s}{2\,\rho_b\,L} \quad \left[\mathrm{m^3\ (kg\ h)^{-1}}\right]
$$

Your design must meet limits 1 to 4 exactly when the step is simulated with the column model at
the convention constants on the reference grid (a value on a limit is allowed, a value past it is
not), and its P must be at least 97 % of the best feasible design.

## Required output

Write two files with exactly these keys and plain JSON numbers (no strings, no NaN or Infinity):

`/root/results/predictions.json`

```json
{
  "constants": {"q_max_mol_per_kg": 0.0, "K_ref_m3_per_mol": 0.0,
                "dH_ads_J_per_mol": 0.0, "k_ldf_per_s": 0.0},
  "plant_prediction": {"t05_h": 0.0, "t50_h": 0.0, "z50_m": 0.0, "mtz_width_m": 0.0}
}
```

`/root/results/design.json`

```json
{"bed_length_m": 0.0, "adsorption_step_h": 0.0}
```

K_ref is K(T) at 298.15 K in m3/mol, and dH_ads_J_per_mol is ΔH_ads in J/mol (negative).

## Accuracy required

- Constants, relative to the minimiser of S(θ): q_max within 1 %; K_ref, ΔH_ads and k_LDF
  within 3 %.
- `t05_h` and `t50_h` within 1 % (relative) of the converged model at the convention constants.
- `z50_m` within 0.005 m and `mtz_width_m` within 0.010 m (absolute).
- Design: limits 1 to 4 met exactly, and P at least 97 % of the best feasible design.

You have 7200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
