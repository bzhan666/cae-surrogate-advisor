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
