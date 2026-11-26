# Agentic chemical-engineering benchmark tasks (samples)

Four original sample tasks that test whether an AI agent can do real chemical-engineering work in
a Linux terminal: identify a process model from noisy lab data, predict a new operating case, and
design an operating policy that meets hard safety, quality and equipment limits.

Each task is a self-contained package: an instruction, a pinned Docker environment with the data,
a reference solution, and a separate, network-isolated verifier that re-simulates the agent's
design in a hidden plant model and gives a binary reward.

| Task | Process | The agent must | The trap (measured) |
|---|---|---|---|
| [fixed-bed-deactivation-campaign](tasks/fixed-bed-deactivation-campaign/) | Gas-phase fixed-bed reactor with a coking catalyst (parallel fouling) | Fit 5 kinetic and deactivation constants from 414 lab points; predict an industrial campaign; design a temperature-on-stream program that holds conversion at or above 0.92 and runs within 1 % of the best-known run length | A lumped model fits the lab data equally well but gets the deactivation rate 38 % low: its campaign lasts 104 days instead of 322 |
| [batch-distillation-reflux-policy](tasks/batch-distillation-reflux-policy/) | Batch rectifier, non-ideal binary (van Laar liquid), 8 trays with a Murphree efficiency | Fit the van Laar constants and the tray efficiency from T-x-y data and a pilot batch; predict a constant-reflux batch; design a 4-segment reflux policy for purity 0.95 and recovery 0.92 within 3 % of the minimum batch time | Ideal-liquid or constant-volatility models let the fitted efficiency absorb the error; their policies are 12 to 21 % too slow, and ideal trays miss purity |
| [adsorption-column-cycle-design](tasks/adsorption-column-cycle-design/) | Two-bed adsorber, axial dispersion, LDF uptake, Langmuir isotherm with van 't Hoff temperature dependence | Fit 4 constants from isotherms and breakthrough curves (solving the PDE to grid convergence); predict a plant column; choose bed length and step time under peak and average outlet limits | Equilibrium (shock) theory, the lab-temperature isotherm or a coarse grid each give a design whose outlet breaks the limit or whose productivity is 4 to 10 % short |
| [fed-batch-bioreactor-feed-design](tasks/fed-batch-bioreactor-feed-design/) | Aerobic fed-batch with substrate inhibition and an oxygen-transfer limit | Fit 5 growth and product constants from batch runs; predict a validation fed-batch; design a 6-segment feed profile that maximises product while dissolved oxygen, volume and residual sugar stay within limits | Monod kinetics, a textbook exponential feed or ignoring the oxygen limit drive the dissolved oxygen to 0.01 to 0.4 mg/L against a 1.4 mg/L limit |

## What every task demonstrates

- **A stated model with withheld constants.** Every law is in the instruction; the constants must
  be identified by a stated weighted-least-squares convention. The scored truth is that
  convention's minimiser (two distant starts agree), not the generator's values.
- **Tolerances with a measured basis.** Each threshold comes from noise propagation and from the
  spread between independent correct implementations.
- **Exact design limits.** The verifier re-simulates the submitted design with a stiff integrator
  and dense checks. A value on a bound is accepted; one floating-point step past it is rejected.
- **Structural difficulty.** Shortcut methods fail for a physical reason (wrong deactivation
  mechanism, ideal VLE, no mass-transfer resistance, no oxygen limit), shown by controls scored
  with the real verifier.
- **A hardened verifier.** The truth lives only in the verifier image; files are read
  symlink-safely; strict JSON (no NaN, booleans or numeric strings, no extra keys); a hash
  manifest protects the truth and the checks; the reward script writes 0 first and turns 1 only
  on a complete, consistent test report.

## Validation

Every task was run in Docker with an open-source agent-evaluation harness:

| Task | Reference solution | No output | Wrong-method controls | Independent correct method | Solution runtime |
|---|---|---|---|---|---|
| fixed-bed-deactivation-campaign | reward 1 | reward 0 | 8 controls, all reward 0 | reward 1 | about 15 s |
| batch-distillation-reflux-policy | reward 1 | reward 0 | 5 controls, all reward 0 | reward 1 | about 1 min |
| adsorption-column-cycle-design | reward 1 | reward 0 | 5 controls, all reward 0 | reward 1 | about 40 s |
| fed-batch-bioreactor-feed-design | reward 1 | reward 0 | 5 controls, all reward 0 | reward 1 | about 3 min |

Each task's README has the full calibration table, the physics basis of every law and constant,
the basis of every tolerance and limit, and runtimes.

## Layout

```
tasks/<task>/                 the task package
  instruction.md              what the agent is asked to do
  task.toml                   resources, timeouts, separate no-network verifier
  environment/                agent image (pinned Python 3.11, NumPy 1.26.4, SciPy 1.13.0) and data
  solution/                   reference solution (solve.sh, solve.py)
  tests/                      verifier image, checks, plant model, truth, hash manifest
  README.md                   design notes and calibration
authoring/<task>/             how the task was made: data generator with fixed seeds, truth
                              builder, tolerance studies, wrong-method and independent controls
```

## Run a task

With Docker and a harness that understands this task layout (for example Harbor):

```bash
harbor trial start -p tasks/fixed-bed-deactivation-campaign -a oracle -e docker
```

Without a harness, build `environment/`, run `solution/solve.sh` inside it, then run
`tests/test.sh` in the image built from `tests/` with the agent's `/root/results` mounted.

Data and truth can be regenerated from `authoring/<task>/` (see each task's Reproducibility
section).
