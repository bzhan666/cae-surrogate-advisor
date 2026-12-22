# G4 - Training Discipline & Acceptance

Hand this checklist to whoever runs the training. The advisor does not launch
jobs; the advisor verifies the plan against this list.

## 1. Loss design

- **Per-case physical relative error** as the objective when inputs span
  orders of magnitude:
  `loss = 0.5 * (||dU||²/||U||² + ||dS||²/||S||²)` per case, averaged.
  Pooled z-score MSE silently optimizes "average-case" accuracy and fails
  small-magnitude cases (measured: displacement relL2 stuck at 1.4-4.5 with
  pooled MSE; dropped to 0.71-0.79 with per-case loss).
- Normalization: z-score/min-max INPUTS and label channels fitted on TRAIN
  only. Always denormalize before computing reported metrics.
- **Hard-enforce known Dirichlet BCs** on the prediction (zero displacement at
  fixed nodes) in training, validation, and export - identical treatment.
- Never add gravity as input if it is a constant present in all runs; model it
  as intercept/baseline (and tell the user NOT to double-count it downstream).

## 2. Optimization & resuming

- AdamW + cosine decay works for MGN/Transolver-class models; bf16 autocast.
- Gradient clipping norm 1.0 for transformers/attention models from step 1
  (an 8.8M-param attention model exploded to loss 60 without it).
- Loss warmup (normalized MSE -> target loss) for attention models.
- Resuming a completed schedule pins CosineAnnealingLR at eta_min (its update
  is recursive, scaling the current LR). When extending training, explicitly
  set param-group LR to the closed-form cosine value at the resume fraction.

## 3. Monitoring & stopping

- Validate every k epochs on the full validation split; track per-field-group
  relative L2 in PHYSICAL units, global and evaluation-mask region.
- Keep best-checkpoint (by a single documented score, e.g. 0.5*(U+S) relL2)
  AND last-checkpoint (with optimizer/scheduler state for resume).
- Plateau auto-stop: stop after P consecutive validations without a new best
  (P ~ 25-40 epochs), with a minimum-epochs floor. Protect: stopping must
  never delete the best checkpoint. Log every decision (continue/STOP +
  reason) to a decisions file.

## 4. Acceptance protocol

Report ALL of these, never a single number:
- Per-field relative L2: global AND evaluation-mask region, per case + mean
- Peak quantity comparison (e.g. max von Mises predicted vs truth, per case)
- Visual acceptance: side-by-side contour maps of at least one good and one
  worst case (ParaView state or exported VTUs with truth+pred in one file)
- BC sanity: predicted field ~ 0 on fixed/Dirichlet nodes
- Inference latency bench (pure forward, warmup + mean, GPU and/or CPU)
- Deployment artifact roundtrip: ONNX output vs source weights output, max
  abs diff must be float32-rounding scale
- Applicability domain statement: which inputs/poses/ranges were validated;
  extrapolation warnings (see §5)
- UQ / OOD pointers: GPR predictive variance, SMT
  conformal tools, or input-domain distance checks - state WHERE the model
  is expected to fail before deployment, not after

## 5. Failure catalog (real incidents - do not repeat)

| Incident | Symptom | Root cause | Fix |
|---|---|---|---|
| Pooled-normalization loss failure | One field stuck at high relL2 while others converge; small-load cases visually wrong | Cross-case magnitude variance dominates pooled statistics | Per-case physical relative loss |
| S-head collapse | Field relL2 pinned at ~1.0 (predicting ~zero) for entire run | Attention model optimization instability | Clip + warmup + lower LR; if still failing, abandon architecture |
| Frozen LR on resume | Resumed training makes no progress | CosineAnnealingLR recursive update with completed schedule | Set closed-form LR at resume fraction |
| Layout bug in metrics | "U relL2" absurd (1e8) while overall diff tiny | U sliced from interleaved [N*9] vector without reshape | Reshape [N,9] first, then slice columns |
| ONNX graph corruption | Runtime output diverges from weights output | Framework export helper re-versioned the graph | Use plain `torch.onnx.export`; roundtrip-validate |
| Late linearity discovery | Weeks of neural training on an exactly-linear task | No affine baseline gate | G1 gate: always fit affine basis FIRST |
| Data-coverage surprise | Error on off-nominal cases 2-3x worse than nominal | Lateral/parametric directions under-sampled (±5-10% perturbations only) | Document domain; extend sampling; no model-side fix exists |
| Zero/small-magnitude outputs | Relative error = inf or dominated by round-off (e.g. snapshot with 6.6e-7 m displacement; design point (0,0) -> (0,0,0)) | Relative metric undefined at zero | Report absolute error for those rows/snapshots and exclude them from the relative statistic |
| Over-learned single scenario | Tight tolerance on one learning scenario improves it but other scenarios diverge | ROM too specific to one trajectory | Train on 2+ scenarios covering the space; choose complexity/tolerance on held-out scenarios (Twin Builder WS13.1) |

## 6. Projection ROM discipline (Route F, state-space inputs)

Applies when the input is a first-order state-space model
(`A`/`B`/`C`[/`D`][/`E`] from `.mat`, `.npz` or a ROM Builder `.red`), not
a sampled dataset. There is no train/test split: the full-order model is
the reference.

- **The projection residual is not the error.** A rational Krylov basis
  matches its shifts exactly and can still miss the transient. Validate
  every candidate order against the full-order unit-step response per
  input/output pair (`relL2` over the whole horizon) and reject unstable
  candidates (max Re(eig) >= 0) regardless of their error.
- **Horizon**: default `T_end = horizon_factor / |Re(p_slowest stable)|`
  with `horizon_factor = 6`, `dt = T_end / steps` with `steps = 600`. Six
  time constants let the step response settle; a shorter horizon hides
  steady-state error, a longer one only adds cost. Pass `horizon=<seconds>`
  when the application defines one.
- **Reference vs package discretization**: the fitter validates with
  exact zero-order hold on the FOM up to 1000 states (one matrix
  exponential per horizon); larger systems fall back to second-order
  BDF2 substeps (two backward-Euler half steps start the recursion, then
  one sparse solve per substep) and record
  `reference_discretization="bdf2_substeps"`. The substep count comes
  from a wall-clock budget (`truth_budget_seconds`, by default half of
  the `fit_surrogate` timeout) divided by the measured solve time, or
  from an explicit `truth_substeps=`; a precheck refuses to start when
  even one substep per step cannot fit the budget. Candidates always
  roll out with exact ZOH, the same integrator as the package, so the
  validated object is the deployed object. First-order implicit Euler
  was retired because its truth error is proportional to 1/substeps: on
  a 1600-state heat model it needed 64 substeps to reach 2.8e-5 while
  BDF2 reached 3.1e-6 with 4 at the same cost per substep.
  `train_metrics.reference_error_estimate` runs the same BDF2 scheme on
  the ROM and measures how much truth error contaminates the measured
  relL2; `validation.effective_relative_l2 = max_rel_l2 + estimate` is
  what the deployable threshold is applied to, and a veto is added when
  the estimate exceeds half the threshold or cannot be resolved.
  `implicit_euler_deviates_from_package_by` is informational only (it
  tells a Modelica integrator how far backward Euler is from the
  package). `deployable_vetoes` lists every reason a numerically
  acceptable candidate was refused (fewer than 10 samples per fastest
  period, reference error estimate above half the threshold or
  unresolvable).
- **IRKA**: `irka_projection="orth"` (default) leaves the projected `E`
  different from identity, so return to standard form with a linear solve
  and reject the candidate when `cond(E) > 1e12`. Real shifts on real
  matrices produce complex Krylov columns - take the real part of the
  basis, never drop the imaginary component of the shifts. Systems larger
  than `irka_dense_limit` run IRKA on a Krylov stage basis of
  `irka_stage_factor * max(orders)` columns; `converged=False` then
  describes the stage iteration, not the reduced model - report it next
  to the measured relL2, never instead of it.
- **Shift choice**: `shift=0` matches the DC gain but makes `A - 0*I`
  singular on many structural models; the fitter falls back to the real
  part of the stable pole closest to the imaginary axis and records
  `projection.shift_rule`. Pass `shifts=...` explicitly when a frequency
  band matters.
- **Dead inputs**: a zero column of `B` cannot be reduced. Report it in
  `dead_inputs`, give it `selected_order: 0` in `channels` and exclude it
  from the validation metric.
- **Vendor comparison**: simulate the `.red` container's vendor ROMs on
  the same horizon and quote the simulated relL2, not the nominal fidelity
  in the manifest. State plainly when the vendor ROM is better at the
  same order (S11 MotorShaft: vendor AKSA 72 states 4.6e-9 vs our Krylov
  72 states 6.0e-8).
- **Selection rule**: the smallest order under the deployable threshold,
  not the best order. When that order is close to the full order, say so -
  the ROM is not worth shipping.
