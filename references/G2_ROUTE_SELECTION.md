# G2 - Route Selection (Full Spectrum)

Select the route AFTER the G1 verdict. The spectrum below spans classical ROM,
classical ML, and neural operators - they are complementary, not an upgrade
ladder (a neural operator is not "POD 2.0").

The expected recommendation for every layout the advisor can detect is
tabulated and tested in `references/RECOMMENDATION_BENCHMARK.md` (the
official Twin Builder workshops as reference cases plus the engineering
selection table of the project knowledge map).

## Route selection by data characteristics

`plan_training(route="auto")` matches data type to the best route. There is no
fixed priority order - each route is a primary recommendation when the data
matches its strengths. Route A only enters the candidate list with
`g1_verdict="EXACT"` passed from `g1_linearity`; without a verdict AUTO
recommends the next candidate and the gap says why A was skipped.

| Data characteristic | Best route |
|---------------------|-----------|
| EXACT affine/linear map (`g1_verdict="EXACT"`) | A |
| Fixed-mesh field, NOT_LINEAR, low-rank | B |
| Transient/scenario dynamics | C |
| Scalar response surface | E |
| Equations/matrices available | F |
| Geometry-varying, high-rank, strong nonlinearity | D |

## Route table

| Route | Data/task situation | Method | Library |
|---|---|---|---|
| A | G1 passed: affine fit exact | Linear basis surrogate (ship it, done) | numpy lstsq (+ ONNX wrap) |
| B | Linear fails, SVD energy decays fast (low-rank field space) | POD + coefficient regression: RBF / Kriging / MLP - **detail: `references/G2_POD_SURROGATE.md`** (Reduction x Approximation selection, rank cross-validation, EZyRB tutorials) | **EZyRB** (packaged), OpenTURNS (KL+PCE, UQ), SMT (kriging scalars) |
| C | Dynamics is the task (transient snapshots, FRFs, input-output traces) | DMD / Koopman / EDMD / DMDc for linear-ish dynamics; time-domain vector fitting (TVDF) or frequency-domain Polymax / FRF vector fitting for input-output data; AE-LSTM / Neural ODE for strong nonlinearity | **PyDMD** (DMDc etc.); pyMOR / scipy for vector fitting; neural: AE-LSTM / Neural ODE |
| D | Nonlinear, high-rank fields (geometry varies, strong physics) | Neural operator on PhysicsNeMo (continue to G3) | PhysicsNeMo; alternatives: DeepXDE, NeuralOperator |
| E | Only scalar/vector engineering outputs needed (Cd, Cl, peak stress, efficiency maps) | Response-surface surrogates: polynomial (start with minimal-size / term selection), RBF, Kriging, MLP, XGBoost; no fields | **SMT** (kriging/RBF/PCE/mixed-integer), GPR, XGBoost; `scripts/scalar_linearity_check.py` for the gate |
| F | You own the discretized equations (or A/B/C/D matrices) and want projection ROM with error bounds | POD-Galerkin / LSPG + hyper-reduction; Krylov moment matching (AKSA), balanced truncation, minimal realization. **Executable for state-space data (`.mat` / `.npz` / ROM Builder `.red`): `fit_surrogate(route="F", params="method=krylov|irka|both")`** - see "Route F details" below | **scipy** (rational Krylov; the default and only required stack); pyMOR (optional IRKA; + FEniCS/deal.II backends); **libROM** (MPI-parallel, MFEM) |

### Route C details (dynamic data)

- **LPV**: build local LTI models at fixed scheduling-parameter values, then
  interpolate (PCHIP / positive interpolation). The scheduling domain must be
  covered; initial offsets per parameter value differ and must be reconciled
  before interpolation. Only one scheduling parameter is supported by most
  tools (e.g. Twin Builder 2022R2).
- **Input/output reduction**: with many channels (e.g. 11 pressure curves or
  11 displacement monitors), SVD the channels first. Choose reduction
  scenarios that cover the parameter space and validate reconstruction on
  held-out scenarios - a mandatory step before evaluating the ROM.
- **Per-response time grids**: step-response files may have different end
  times and adaptive dt per input; fit each response on its own time base.
- **Conservative pins** (Twin Builder ConPin_Info): keep the port mapping;
  they are not free inputs.

### Route F details (projection ROM on state-space inputs)

- **Executable scope**: `fit_surrogate(route="F")` takes the first-order
  matrices (`A`/`B`/`C`[/`D`][/`E`]) from a `.mat` (v5/v7), `.npz` or a
  Twin Builder ROM Builder `.red` container and projects them with a
  rational Krylov basis (`method=krylov`, scipy only) and/or pyMOR IRKA
  (`method=irka|both`). A descriptor form `E*dx/dt = A*x + B*u` is
  factored to standard form first.
- **Selection**: every order in `orders` is validated against the
  full-order unit-step response per input/output pair (exact ZOH up to
  1000 states, budgeted second-order BDF2 substeps on larger FOMs,
  horizon `6 / slowest stable pole`, 600 steps by default); unstable
  candidates are rejected and the smallest order whose
  `effective_relative_l2` (`max_rel_l2 + reference_error_estimate`) is
  under `deployable_rel_l2` (1e-4) is selected. `order_scan` keeps every
  candidate, including rejected ones and the IRKA convergence flag.
- **Vendor baselines**: when a `.red` container is present, its vendor ROMs
  are simulated on the same horizon (`official_comparison.status`:
  `compared` / `no_vendor_baseline` / `missing`). The nominal fidelity in
  the container manifest is advisory; the simulated relL2 is the number to
  quote.
- **Not executable**: parametric or nonlinear operators (POD-Galerkin /
  LSPG with hyper-reduction, pyMOR greedy sampling) stay plan-level - they
  need the solver environment, not a matrix file.

## Cross-cutting decisions

1. **Field vs scalar outputs (task intent).** The same package can carry
   both deliverables (for example per-sample `params.json` + `forces.json`
   next to surface VTPs). `g0_audit` reports `capabilities` and sets
   `task_intent_required` when both are present; record the intent before
   G1 and pass it to `plan_training(task_intent=...)`.

   | `task_intent` | Gate chain | Candidate routes |
   |---|---|---|
   | `scalar` | scalar G1 (`scalar_linearity_check`) | E, B (A only with `g1_verdict="EXACT"`) |
   | `field` | geometry-varying G1 (resample + affine + POD spectrum) | B when the spectrum decays fast; otherwise G3 -> D |
   | `both` | scalar chain first (cheap; its nonlinearity verdict is a prior for the field chain), then the field chain | both lists |

   Under `field` intent the geometry-varying G1 is the gate. The scalar G1
   is not required for that deliverable, so skipping it is not a gate
   violation; when a scalar chain was run (`both`, or an earlier scalar
   pass), carry its nonlinearity verdict into the field report as a prior.

   Scalar outputs -> Route E first (cheap, interpretable, UQ for free with
   GPR). Fields -> A/B/C/D. When the intent is not given, `plan_training`
   assumes `scalar` and flags `intent_assumed: true`; confirm it with the
   user rather than training on an assumption.
2. **Geometry fixed or varying?** Fixed mesh keeps one basis/graph for all
   cases (cheap). Varying geometry pushes toward geometry-aware operators
   (DoMINO-style) or mesh-graph approaches.
3. **Static or transient?** Static maps favor A/B/D; transient favors C or
   auto-regressive neural rollout - and raises the error-accumulation issue
   (§ evaluation). A first-order state-space model (`A/B/C[/D]` matrices)
   favors F.
4. **FE budget.** pyMOR greedy sampling plans which high-fidelity cases to
   compute next; LHS design + corner/face-center sampling is the cheap
   version. Document the sampled domain - it defines applicability.

## Beyond the surrogate: application-phase pointers

Training the surrogate is the middle of the chain;
flag these downstream routes in the advisory report when relevant:

- **Inverse problems / parameter identification**: reuse the trained forward
  surrogate in an optimization loop - `mu* = argmin ||F_hat(mu) - y_obs||² +
  λR(mu)`. No reverse network needed.
- **PINN / PINO**: physics-constrained training or physics fine-tuning of an
  existing surrogate (PhysicsNeMo user-guide pinns-tutorials; also the
  Stokes MGN physics fine-tune example). Norne/EnKF toolchain was
  environment-checked in this project (status: ready, no data yet).
- **Data assimilation / state estimation**: Kalman-family / 3D-Var / 4D-Var
  - the digital-twin chain is
  Forward Surrogate + Inverse + DA + UQ.
- **OOD / UQ signals**: GPR predictive variance,
  SMT explainability/conformal tools, input-domain checks against the
  sampled coverage. An advisor report should state WHERE the model is
  expected to fail before anyone asks.

## Sampling discipline (applies to every route)

- Fix splits in a manifest; parent/child or same-family cases must not leak
  across splits.
- Record per-input extremes per split; extremes are NOT a rectangular domain.
- Numeric rank of the input matrix must equal the parameter count; degenerate
  directions cannot be learned.
- Fit normalization/POD/ROM statistics on TRAIN only.
- Dynamic data: coverage is on input **trajectories**, not the min/max box.
  Two scenarios can share identical ranges while the ROM fails on one of
  them; validate on held-out trajectories (Siemens CFD dynamic ROM case:
  all four scenarios 300-1000 K / 3-5 m/s, single-scenario ROM failed).

## Library quick reference (grounded tutorial index: `references/TUTORIALS_CLASSICAL.md`)

| Library | Strengths | Start here when |
|---|---|---|
| EZyRB | POD + RBF/Kriging/ANN coefficient regression, minimal code | Route B, engineering field surrogates |
| SMT (ONERA) | Kriging/RBF/PCE + **PODI field ROM** + multi-fidelity GP + EGO sampling + LHS | Route B/E, multi-fidelity meshes, UQ, budget-limited sampling |
| pyMOR | Projection ROM theory, greedy, error estimators, Krylov/BT/MinReal, FEM bindings, NN-ROM reductors | Route F, formal error bounds, sampling planning |
| PyDMD | DMD variants incl. **ParametricDMD**, PiDMD, DMDc, mrCOSTS | Route C |
| OpenTURNS | KL decomposition, PCE, Kriging, full UQ pipeline | Route B + uncertainty quantification |
| modred | Classic POD/balanced truncation | Reference implementations |
| **libROM (LLNL)** | **MPI-parallel projection ROM + DMD on MFEM meshes; greedy local pROMs; DEIM/S-OPT/EQP hyper-reduction; ROM-in-loop optimal control** | Large/parallel FEM FOMs; greedy FE sampling at scale |
| PhysicsNeMo | Neural operator framework (FNO/MGN/BSMS/Transolver/DoMINO/DeepONet) | Route D |
