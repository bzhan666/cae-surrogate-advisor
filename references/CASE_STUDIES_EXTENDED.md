# Extended Case Studies - CFD & Dynamics Datasets (extended evidence base)

Four additional datasets from the same project family, audited for G0 and
routed per G2/G3. These extend the empirical base beyond structural static
(see CASE_STUDY_BOOM.md) into transient dynamics, external aero, and
crash-worthiness. Status per case reflects project state as of 2026-12.

## S1 - Vortex shedding MGN (cylinder flow) - COMPLETED

| Item | Content |
|---|---|
| Data | DeepMind cylinder-flow tfrecords (train/valid/test) + meta.json; 600-step trajectories, dt=0.01 (COMSOL) |
| Fields | static: `mesh_pos[2]`, `cells`, `node_type`; dynamic: `velocity[2]`, `pressure[1]` |
| Task | transient rollout on a fixed mesh - auto-regressive MGN |
| Route | D (neural operator); G2 note: DMD/PyDMD is the classical alternative for modal analysis of the same snapshots |
| Framework entry | PhysicsNeMo meshgraphnet example (tfrecord datapipe) |
| Status | **Training completed (25 epochs, ~2.1 h/epoch); inference + UI done** |

Measured results (validation, 10 held-out samples, 600-step rollout):
- mean relL2: u = 0.039, v = 0.139, p = 0.135; worst sample v = 0.458
- rollout error accumulation (first-10 vs last-10 steps): u 0.0069 -> 0.0599
- artifacts: `validation_summary.json`, animations, checkpoint ep24

G0 traps: tfrecord is not VTU - needs the PhysicsNeMo tfrecord datapipe, not
pyvista; `node_type` encodes BC regions (inflow/wall/freestream) - verify
before using as a feature; rollout error accumulation must be evaluated
per-step, not only at the last step.

## S2 - AirFRANS airfoil external aero (point clouds) - 4 TRAINING BATCHES COMPLETED

| Item | Content |
|---|---|
| Data | 1000 cases; per case 3 files: `*_aerofoil.vtp` (surface), `*_freestream.vtp` (far-field box), `*_internal.vtu` (volume interior) |
| Task | steady 2D external aero (SST RANS) on point clouds; filename encodes the case parameters (shape/inflow interpolation values) |
| Route | D - geometry/point-cloud parametric field surrogate; PhysicsNeMo AirFRANS example |
| Status | **4 training batches completed** (MLflow sqlite + per-batch eval jsons); artifacts under `workspace/output/<batch>/` |

Measured results (MLflow `globe_airfrans/workspace/output/mlflow.db`;
formal batches: `20261113_053931`=scarce, `20261116_013722`=full,
`20261119_032702`=reynolds, `20261124_055337`=aoa):

| Batch | test_loss (final) | 50-airfoil eval: Cd mean_abs / Cl mean_abs | single-test-airfoil force errs |
|---|---|---|---|
| scarce | 0.0200 | Cd 18.96 / Cl 7.88 | Cd rel 126%, Cl rel 100% |
| full | **0.00141** | **Cd 6.42 / Cl 2.08** (~3x better than scarce) | Cd rel 239%, Cl rel 25% |
| reynolds | 0.0034 | eval json (different schema, no summary) | Cd 108%, Cl 95% |
| aoa | 0.0194 | eval jsons (full/mid split) | **Cd 28.7%** (best), Cl 796% |

Two lessons, both matching the project rule of thumb ("field error ≠ engineering
quantity error"):
1. Field-component losses are small (C_p ~4e-4) while integral force
   coefficients show tens-of-percent relative errors, especially on
   tiny-Cd airfoils (Cd~0.003: abs err 0.0016 = 44%).
2. Domain-extension batches (reynolds/aoa) trade nominal test_loss for
   coverage; per-batch eval must be compared on the SAME evaluation set
   before claiming improvement (the four batches used different eval
   manifests/schemas - an audit trap: eval results are not directly
   comparable across batches without normalizing the eval set).
   Console-log trap: `train_log.txt` used overwrite redirection (`*>`), so
   only the LAST batch's console output survives - rely on MLflow for
   full-batch history.

G0 traps: three files per case must be combined per the AirFRANS convention
(inflow velocity is interpolated from freestream boxes); the filename IS the
parameter encoding - parse it rather than trusting folder order; SST RANS
fields include turbulence quantities - check whether the surrogate models
them or only velocity/pressure.

## S3 - TeslaModel3 crash frame series - MGN TRAINED + INFERENCE DONE

| Item | Content |
|---|---|
| Data | 27 cases x 2,238 VTU frames; shell mesh 52,144 nodes / 7,670 cells |
| Per-frame arrays | `Velocity (N,3)`, `Acceleration (N,3)` only - **displacement is implicit in the per-frame mesh coordinates** |
| Task | transient crash dynamics (LS-DYNA-origin); PhysicsNeMo crash example (convert scripts provided) |
| Model | **MeshGraphNetTimeConditionalRollout**, 300 epochs, 28.8 s/epoch |
| Status | **training completed (300 ep, val MSE 8.72e-3, plateaued from ~ep291); inference generated 24 frames (`output_tesla_crash/frame_000-023.vtp`)** |

Measured results: validation MSE 8.72e-3 at ep300 (flat from ep291 - cosine
tail); checkpoints saved every 50 ep.

G0 traps: no explicit U array - displacement must be computed by differencing
frame coordinates against frame 0 (audit the mesh deformation first!); 2,238
frames/case makes naive training sets enormous - subsample frames; shell
mesh (surface cells) - thickness/section properties live in the solver deck,
not the VTU.

## S4 - Bumper beam crash package (GeoTransolver one-shot) - TRAINED + INFERENCE DONE

| Item | Content |
|---|---|
| Data | HuggingFace `AIRBORNEPANDA/BumperBeamCrashExample` (OpenRadioss bumper front-crash), curated to VTP: 124 train / 7 val runs, 11 frames each (10 ms) |
| Targets | `effective_plastic_strain`, `stress_vm` (per frame) |
| Global features | `velocity_x`, `thickness_scale`, `rwall_origin_y` |
| Model | **GeoTransolver one-shot** (predicts the whole 10-step trajectory in one forward); Muon optimizer (needs PyTorch >= 2.9; adam fallback documented) |
| Out_dim coupling | `out_dim = (num_time_steps - 1) * (3 + n_targets)` - wrong value crashes on the first batch |
| Status | **trained to epoch ~1108 (6.5 h, 21 s/epoch, train loss ~3e-5); inference completed for all runs** |

Measured results (validation every 10 epochs, channel MSE):
- overall MSE @ep1100 = 2.0e-4; per channel: ch3 (plastic strain) 1.3e-5,
  ch4 (VM stress) 3.7e-4; displacement channels ~2e-4
- final-timestep MSE ~2x the all-step mean (one-shot degrades at the end of
  the horizon, as expected)
- inference completed for all runs; predicted fields saved per frame
- artifacts: checkpoints every 10 ep (`GeoTransolverOneShot.*.mdlus`),
  train/inference logs under `code/crash/{logs,outputs}/`

**Cross-evidence for G3**: GeoTransolver trains successfully on this task
(one-shot trajectory prediction on a small bumper mesh, Muon optimizer)
while it failed twice on the box-boom static two-field task with AdamW.
Failure is task/setup-specific, not architecture-universal. The box-boom
retry checklist (clip/warmup/LR) plus the Muon option are the paths to retry.
Official adaptation guide: docs.nvidia.com "GeoTransolver for Rotor37
Compressor Blades" README has an **"Adapting this recipe to another
dataset"** section - follow it for the box-boom retry.

## S5 - QUO-FEM qfem0034 surrogate (physicsnemo-sym, BC-constrained MLP) - COMPLETED

| Item | Content |
|---|---|
| Framework | **PhysicsNeMo-Sym** (not core PhysicsNeMo) - PINN-style constraint training |
| Data | QUO-FEM qfem0034 benchmark structure; FEM responses in kN; 90-sample held-out set |
| Model | fully_connected MLP, 256 x 4 layers (ckpt 1.3 MB) |
| Constraints | pointwise BC (`constraints/pointwise_bc.vtp`) + data loss `loss_force` |
| Optimizer | Adam lr 1e-3, exp decay 0.98/500; 20,000 steps; grad clipping at norm 0.5 (active throughout, grad_max ~0.03) |
| Status | **completed**; held-out RMSE 0.986 kN, max err 15.2 kN on force range [-301, 301] kN = **rel RMSE 0.164%** |

Measured results:
- train loss_force: 7.13e4 -> 4.26 over 20k steps (normalized units; the
  huge initial value is unnormalized loss, not instability - no spikes)
- held-out rel RMSE 0.164% - second-best model in the whole project after
  the exact linear bases, achieved with a small MLP + BC constraint
- artifacts: `surrogate.0.pth`, `optim_checkpoint.0.pth`,
  tfevents + extracted `train_log.txt`, hydra config

Route: this is the PINN-adjacent route: data loss + pointwise BC
constraint instead of pure supervised regression. Evidence: the BC-constrained
sym-MLP reached 0.16% on a task class (FEM responses) where full neural
operators struggled (boom v2: U 0.70 / S 0.19). For small-param-count FEM
response surrogates, sym-style BC-constrained MLPs are a strong default.

Note: the session title said "Norne PINO + EnKF environment check" - the
Norne/EnKF part was environment preparation only; the completed training is
quofem-qfem0034. Norne dataset/training remains open (Open items 5).

## S6 - Ahmed body external aero (NVIDIA ML dataset) - G1 gate: NOT linear

| Item | Content |
|---|---|
| Data | NVIDIA Ahmed-body ML dataset: 508 surface VTP cases (408 train / 50 val / 50 test), each a DIFFERENT geometry (L/W/H/ground clearance/slant/fillet params); ~47k-92k points per case, surface-only |
| Fields | OpenFOAM RANS surface fields: U(3), p, wallShearStress(3), nut, k, omega, yPlus (11 channels/point) |
| Inputs | 8 params per `caseXXX_info.txt` (Length, Width, Height, GroundClearance, SlantAngle, FilletRadius, Velocity, Re) - Re derived from V&L, so 7 independent |
| Task | geometry-varying external aero field prediction (Route D territory) |
| Status | **G0 audit + G1 gate completed** (first live trial of the advisor workflow) |

G0 traps found LIVE (added to the catalog):
1. **Per-case node counts differ** (56,896-92,213) - geometry varies, raw
   fields cannot be stacked across cases.
2. **VTP declares more points than the point arrays carry** (case10: 70,661
   declared vs 70,250 array rows - unreferenced verts). Align to the ARRAY
   length, never `grid.n_points`.
3. Input format is key-value INFO TXT (not JSON) - trivial parser, but a
   distinct input-source type for the audit script.

G1 gate (adapted, consistent-sampling approach):
- reference set = decimated normalized (per-case bbox) points of first train
  case (14,050 pts); per case, scipy cKDTree nearest-neighbor match ref ->
  case points; match distance median 0.0052 (normalized, shapes nearly
  coincide) / max 0.2644 (some geometries deviate substantially).
- Affine fit (408 train, with intercept): **test mean relL2 = 0.542 ->
  NOT linear**, as expected for CFD where slant angle changes separation
  topology. Verdict: geometry-varying aero needs Route D.
- Reproduction script: `ahmed_g1.py` (boom_mgn project) was the template for
  G1 gates on geometry-varying datasets (normalize + KDTree match); since
  v0.2 it ships as `scripts/geometry_varying_linearity_check.py`, which adds
  the match-distance gate (`--match-tol`) - with max 0.2644 this dataset's
  0.542 is an upper bound on the nonlinearity, not a clean measurement.

Neural baseline already trained by the team (aero_graph_net experiment):
- Re-verified 2026-12-11 on a 60/15 subset with the v0.2 script (real scipy,
  physicsnemo 26.03 container): design matrix 60x9, numeric rank 9,
  cond 13.9, match distance median 0.0052 / max 0.2214 -> NOT linear
  (max 1.54). The 0.542 above is the full-dataset (408/50/50) MEAN from the
  v0.1 script; the subset figure is a MAX - the two are not directly
  comparable, and the verdict is identical either way.
- MGN, 500 epochs (~14.5 min/epoch, 869s), loss = RRMSE: train 0.152,
  **validation 0.2268, plateaued from ~ep490** (LR fully decayed).
- Inference outputs at ep60/340/500 (`ahmed_mgn_infer_ep*`).
- BSMS-MGN config prepared (`conf/experiment/ahmed/bsms_mgn.yaml`,
  inherits mgn.yaml, overrides model + datapipe) - NOT yet trained.
- Advisory tie-in: affine G1 baseline 0.542 vs neural val 0.227 confirms
  the task needs Route D; the BSMS run is the natural next experiment
  (multiscale targets exactly the long-range geometry coupling).

## S7 - airplane1 (OpenFOAM sonicFoam transient, single case) - G1 gate: N/A

| Item | Content |
|---|---|
| Data | OpenFOAM native case (sonicFoam compressible transient), ~60 stored time steps 0-0.21 s (dt 3e-6, adaptive), ~3.7 GB; mesh ~10^5 cells; MPI-parallel |
| Fields per step | primitives: rho, U(3), p, T, phi; derived: Ma, vorticity(3), mag(vorticity), Q, Lambda2, enstrophy, thermo-mu |
| Inputs | NONE - single case, zero parameter variation |
| Task (user intent) | "train a surrogate" |
| Status | **G1 gate: N/A - advisor correctly refused to recommend training** (first live trial on unseen data) |

Verdict logic: a parametric surrogate needs >= 2 varying inputs; this dataset
has none, so linear/nonlinear classification is undefined. The advisor's job
here is to PREVENT wasted training and redirect:

- Route C only (single-trajectory dynamics): POD (60 snapshots) + PyDMD
  single-trajectory DMD - modal analysis / time continuation, NOT a
  parametric surrogate (cannot extrapolate to new conditions).
- To get a real parametric surrogate: batch >= 20-50 cases (LHS over e.g.
  Ma / AoA / sideslip), then re-run the full gate sequence starting at G1.
- Storage lesson: derived fields (Ma/Q/Lambda2/enstrophy/vorticity) are
  ~40% of per-step volume and recomputable from primitives - keep
  primitives (rho/U/p/T) as training targets, recompute derived on demand.

This case completes the G1 verdict catalog: EXACT-linear (ship basis),
NOT-linear (route D), and **N/A-insufficient-data (redirect or expand)**.
Since v0.2 the N/A branch is encoded in SKILL.md (G0 exit) and in both G1
scripts, which print the N/A verdict instead of fitting.

## S8 - Battery thermal time series (Simcenter TDVF export) - Route C: ARX dynamics, COMPLETED

| Item | Content |
|---|---|
| Data | Single CSV `battery_thermal.csv`, 848 time steps at dt = 1 s (Simcenter TDVF export), 6 columns, UTF-8 BOM |
| Channels | 4 virtual temperature sensors (Stack 2 monitor a-d) + 1 volume-average heat source |
| Inputs | heat source Q(t), 1 column |
| Task (user intent) | "test the full skill + MCP closed loop on this dataset" |
| Status | **Route C CLOSED LOOP COMPLETED** - first dynamics case: G0 -> G1 -> G2 -> implementation -> acceptance |

Gate chain (all numbers reproducible via `scripts/scalar_linearity_check.py`
and `scripts/route_fits/fit_arx.py`):

1. **G0**: MCP `g0_audit` returns `simcenter_scalar_table` (single-file CSV
   detection, first real-file verification of the v0.5 fix).
2. **G1**: NOT_LINEAR. Affine fit barely beats the train-mean baseline
   (fit mean 0.1587 vs baseline 0.1623, max 0.2188 vs 0.2235). Correct call:
   temperature is driven by the HISTORY of heat input (thermal inertia),
   not the instantaneous value.
3. **G2**: Route C (dynamics). `plan_training(route="C")` returns the PyDMD
   toolchain with implementation recipe and acceptance checklist.
4. **Implementation** (`scripts/route_fits/fit_arx.py`, first-order ARX):
   T(t+1) = a*T(t) + b*Q(t) + c fitted on the first 424 steps,
   sequential simulation over the last 424.

| Channel | static affine (G1 protocol) | ARX shared (pooled) | ARX per-channel | improvement |
|---|---|---|---|---|
| T_a | 0.2046 | 0.1241 | 0.2468 | 1.65x |
| T_b | 0.2188 | 0.1175 | 0.1431 | 1.86x |
| T_c | 0.1086 | 0.0238 | 0.0819 | 4.6x |
| T_d | 0.1028 | 0.0210 | 0.0773 | 4.9x |
| **mean** | **0.1587** | **0.0716** | 0.1373 | **2.2x** |

Modeling lesson (documented in `route_fits/fit_arx.py --help`): the input
coupling b sits at the noise level (~1e-6, DC gain ~1e-4 - essentially
indistinguishable from zero over this window). With the coupling
unidentifiable, the parsimonious SHARED model (3 parameters total,
near-persistence dynamics) generalizes better on the OOD test segment
than 12 per-channel parameters that mostly fit noise. Default mode is
`shared`; use `--per-channel` when channels have distinct, well-identified
time constants.

Identified physics: a ~= 0.9998 (shared) -> tau ~= 5842 s (1.6 h thermal
time constant); the model correctly learns "temperature depends on
history". The per-channel taus (95-291 s) are shorter but their held-out
simulation drifts more under distribution shift - see the modeling
lesson above.

Known limitation (OOD): the held-out segment runs HOTTER (26.6-47.9 C)
than the training segment (22.6-39.0 C) - all models extrapolate, so
T_a/T_b residual RMSE ~5 C is a domain-shift cost, not a model-defect.
A production deployment should re-fit on data covering the operating
envelope or restrict the ROM to the validated envelope (G4 discipline).

Cross-validation note: the independent script's static baseline
(fit-on-train/eval-on-test) reproduces the G1 gate numbers digit-for-digit
(0.2046/0.2188/0.1086/0.1028) - the gate and the reference implementation
agree exactly.

## S9 - SHIFT-Wing CRM surface fields (Luminary/NVIDIA/Otto) - Route B, COMPLETED

| Item | Content |
|---|---|
| Data | HuggingFace `luminary-shift/Wing-sample`; 100-sample subset of the 3,000+ SHIFT-Wing CFD campaign (NVIDIA CRM wing x Luminary Cloud x Otto Aviation, DoMINO ecosystem) |
| Layout | per-sample `merged_surfaces.vtp` + `loads.json` (mach, alpha); fields `Pressure (Pa)`, `Wall Shear Stress (N/m2)`; geometry varies per sample |
| Task | parametric surface-field surrogate; the dataset's intended use is a DoMINO field model (Route D) |
| Route taken | field intent -> G0 -> geometry-varying G1 -> Route B (POD + RBF) as the open-source baseline |
| Status | **Route B CLOSED LOOP COMPLETED** on the dev machine; Route B ceiling documented, Route D handoff recorded |

Two rounds were run on the dev machine (numbers from the v0.18 report;
this machine did not have the 22.3 GB dataset, so only the fixture-level
resampling path is smoke-tested here):

| Round | Samples (train/val/test) | G1 geometry verdict | POD spectrum | Route B validation (global field) |
|---|---|---|---|---|
| Quick | 8 / 2 / 2 | NOT_LINEAR, contaminated (match max 0.097 > 0.05) | 99% @ 6 modes | 4.8% |
| Full | 80 / 10 / 10 | NOT_LINEAR; affine beats the train-mean baseline on 10/10 tests (mean 0.158 vs 0.194) | 99% @ 29, 99.9% @ 38 | **2.98%** (train 2.38%, train/val gap 1.25x) |

Lessons that changed the tool:

1. **Spectrum rank limitation.** The quick-round "99% @ 6" was an artifact
   of having only 8 snapshots; 80 snapshots show 99% @ 29. G1 now prints a
   rank-limitation note below 30 training snapshots and writes
   `spectrum_rank_limited` into the verdict.
2. **Per-point metrics are pathological on wall-bounded fields.** Relative
   error explodes at WSS ~ 0 (stagnation/separation) - a max of 1.4e29 was
   recorded - and hides the meaningful global 2.98%. Route B validation now
   carries a `per_field` block (relative_l2 / max_abs / RMSE per declared
   field); report those numbers for field data.
3. **Route B ceiling.** The global field is credible at 2.98%, but
   per-point accuracy stays limited (max_abs 11.9 kPa at extreme corners).
   A production field surrogate for this dataset is Route D (DoMINO +
   full SHIFT-Wing training set), which is what the dataset was built for.
   Hand off when per-field relL2 must go below ~1% or when the deliverable
   is a pointwise-accurate surface field.
4. **Match-distance contamination is per-case.** The max 0.097 comes from
   individual geometries; the verdict now lists
   `match_distance_per_case` and `match_distance_exceeding` so those cases
   can be re-resampled with a finer `ref_stride` or excluded explicitly.

Dataset builder: `scripts/build_field_dataset.py` converts a VTP series +
per-sample parameter JSON into the Route B snapshot layout using exactly the
G1 resampling (bbox normalization + KDTree nearest to the first training
case), so a G1 verdict transfers to the fit.

## S10 - SHIFT-Crash Yaris frontal crash (Luminary, OpenRadioss) - G1 -> B -> D, COMPLETED

| Item | Content |
|---|---|
| Data | HuggingFace `luminary-shift/SHIFT-Crash`; 100-sample subset (5,000+ in the full campaign) of a 2010 Toyota Yaris frontal-crash campaign (OpenRadioss 2024.1, 56 km/h, 120 ms @ 10 ms = 13 frames, ~376k surface nodes, 6 design parameters, CC-BY-NC-4.0) |
| Layout | one `merged_surfaces.vtp` per sample with all 13 frames embedded as `<field>_t<time>` point arrays (135 point-data arrays); `loads.json` holds the 6 inputs and no outputs; nodes correspond one-to-one across samples (the mesh is deformed, not re-meshed) |
| Task | parametric crash-field surrogate; the dataset names GeoTransolver / DeepONet / FNO / GNN as intended models (Route D) |
| Route taken | field intent -> G0 (`parametric_mesh_series`) -> geometry-varying G1 -> Route B as the open-source baseline -> Route D with a real GeoTransolver |
| Status | **G1 + Route B + Route D ALL RUN on the dev machine** (G1 and Route B on a 30-sample subset, Route D one-shot at full resolution). The built-in `geotransolver_crash` template added in v0.22 is the productised version of the hand-written entry and has **not been re-run on this dataset yet** |

Numbers are from the dev-machine report (`shift-crash-v022-proposal.md`; Linux
containers, PhysicsNeMo 2.3.0 for Route D, RTX 3070 Ti Laptop 8 GB). This
machine did not have the dataset, so the v0.22 template is verified on a
synthetic two-sample VTP fixture only.

| Stage | Setting | Result |
|---|---|---|
| G0 | 100 cases, vtp | `parametric_mesh_series`; `field_surfaces(vtp)` + `scalar_qoi(params.json)`; `task_intent_required: true` -> field |
| G1 | 30-sample subset, 24 / 3 / 3 | 376,593 nodes in every sample; match distance median 0.005 / **max 0.044 < 0.05 -> clean**; affine max 0.511 vs baseline 0.544, mean 0.293 vs 0.361 -> **NOT_LINEAR**; `spectrum_rank_limited: True` (24 snapshots, 99% @ 21 modes); `match_distance_exceeding: []` |
| Route B | POD + RBF, same resampling as G1 | per-field validation: displacement 9.8% / 24.7 mm, von Mises stress 50.1% / 28.3 MPa; global 11.7%; train 2.9% |
| Route D | GeoTransolverOneShot, 7,129,218 params, all 376k nodes, one-shot 12 steps x 5 channels, Adam + activation checkpointing | **1265 s / epoch**; checkpoint 28.6 MB; after the builder fix `not_deployable`, `load_verified: True`, 15-file portable package |
| Route D, 1-epoch check | physical units | displacement RMSE 0.70 / 0.46 / 0.65 mm (final frame 0.23 / 0.18 / 0.80 mm - rigid-body motion learned in one epoch); stress RMSE ~78 MPa (not learned) |

Lessons that changed the tool:

1. **Node correspondence decides whether the geometry gate is clean.** The
   same gate that was contaminated on SHIFT-Wing (match max 0.097 > 0.05,
   S9) is clean on SHIFT-Crash (0.044) because the crash mesh is deformed
   rather than re-meshed, so the KDTree match is near-exact. Read the
   match-distance numbers per dataset; a `NOT_LINEAR` verdict from a
   contaminated gate says nothing about the physics.
2. **Learnability splits by field.** The global 11.7% hides a 5x gap:
   displacement is learnable from 24 snapshots (9.8%), von Mises stress is
   not (50.1%, plastic localisation). Route B validation therefore reports
   `per_field`, and a Route D handoff is triggered by the worst declared
   field, not by the global number.
3. **Route D cost must be visible before launch.** 1265 s / epoch on a
   3070 Ti means a deployable model is a multi-day or data-centre job (S4
   needed ~1100 epochs on a far smaller mesh). v0.22 adds `epoch_time_s` and
   `projected_total_s` to the progress block, so the budget decision is
   made at launch rather than after the first epoch.
4. **`not_deployable` is the honest status after one epoch.** The importer
   built the model, verified the checkpoint load (`load_verified: True`) and
   still refused `deployable`; v0.22 keeps that status even when the builder
   itself fails (`builder_error` is reported alongside, not instead).
5. **Dataset documentation can be wrong about units.** The README says the
   stress arrays are in Pa; values of 0-888 are MPa. G0 reports the declared
   unit, `per_field` RMSEs are in the array's native unit - check magnitudes
   against the physics before trusting either.
6. **13 frames, one frame used.** The v0.22 template consumes the final
   frame (`time_index=-1`) by default; `time_index=all` is available but was
   not trained. Spatio-temporal POD or an autoregressive rollout over the
   13 frames is the next modelling step for this dataset.

Deliverable status: **displacement field -> Route B is a candidate** (9.8%
on 24 snapshots); **stress / plastic strain -> Route D long training**. The
verdict for the SHIFT-Crash campaign as a whole stays open until a
multi-epoch Route D run completes.

Two template bugs found while packaging this case (both reproduced on
synthetic VTP fixtures, since the data is not on this machine): float time
stamps (`displacement_t0.120`) were silently skipped by an `int()` parse,
and `time_index=all` laid the frames out field-major, scrambling the time
and channel axes.

Dev-machine artefacts (not shipped): `boom_mgn/crash_probe.py`,
`crash_build.py`, `crash_chain.py` (+ log), `shift_crash_entry.py`,
`crash_rd_driver.py` (+ log), `crash_reimport.py`, `rd_crash/job2/`,
`rd_crash/pkg2/`; 30-sample subset `D:\shift_crash_sub` (7.2 GB).

## S11 - Projection ROM on state-space inputs (Simcenter ROM Builder demos + synthetic) - Route F, COMPLETED

Three datasets on the dev machine (scipy + pyMOR), run through
`fit_surrogate(route="F", params="method=both")`. Validation is the
full-order unit-step response per input/output pair (exact ZOH up to
1000 states, budgeted BDF2 substeps on larger systems since v0.25.1;
the 186k MotorShaft row below was measured with the earlier
implicit-Euler reference and is being re-measured); the package always
rolls out with exact ZOH. Numbers below are `max_rel_l2` over
input/output pairs.

| Dataset | Full order | Krylov ladder | IRKA ladder | Vendor ROMs (simulated) | Selected |
|---|---|---|---|---|---|
| synthetic `build_state_space` fixture (2 inputs, 1 dead) | 40 | r=2 3.7e-1, 4 5.0e-2, 8 8.5e-7, 16 3.5e-11 | r=2 4.6e-1, 4 8.7e-3, 8 2.3e-6, 16 2.2e-13 (all converged) | MT4 2.1e-1 (nominal fidelity 99.0) | Krylov r=8, 8.5e-7 |
| `demo_beam2D.red` | 73 | 4 4.6e-4, 8 6.3e-9, 16 5.7e-11, 32 unstable (rejected) | 4 6.1e-3, 8 5.0e-5, 16 1.7e-6, 32 2.6e-10 | BT2 2.6e-3, BT4 2.5e-4, MR48 5.7e-11 | Krylov r=8, 6.3e-9 |
| `MotorShaftFull.mat` + `demo_motorshaft.red` | 186 527 | 24 8.8e-6, 48 9.2e-8, 72 6.0e-8, 96 3.2e-8 | 24 2.9e-4, 48 6.2e-6, 72 1.6e-7, 96 3.2e-8 (`converged=False` for r >= 48) | krylov_rom AKSA 72 states 4.6e-9 | Krylov r=24, 8.8e-6 |

Horizons: 6.0 s (dt 0.01 s), 10.9 s and 2372 s; the 186k-state fit
(both methods, four orders each, vendor comparison) took 464 s on CPU.

Lessons:

1. **The vendor ROM can be better at the same order - say so.** On
   MotorShaft the vendor AKSA ROM at 72 states reaches 4.6e-9 while our
   Krylov projection at 72 states reaches 6.0e-8. Our selection picks
   r=24 (8.8e-6, inside the 1e-4 threshold); when size is not the
   constraint the vendor ROM is the better model. `official_comparison`
   reports both numbers so the agent does not have to choose a narrative.
2. **IRKA `converged=False` is not a failure.** On the 186k system IRKA
   runs on a Krylov stage; the stage iteration did not meet `irka_tol` at
   r >= 48, yet the measured relL2 (6.2e-6 ... 3.2e-8) is excellent. The
   flag and the error are reported side by side.
3. **Shift selection matters.** `shift=0` on beam2D leaves `A` singular;
   the fitter falls back to the real part of the stable pole closest to
   the imaginary axis (-0.5501) and records `shift_rule`. Without that
   fallback the Krylov solve fails on a perfectly reducible model.
4. **Reference discretization gap.** The synthetic fixture is small
   enough for exact ZOH, so the fitter's truth and the package agree to
   1.0e-6. The implicit-Euler truth differed from the package by 1.2e-2,
   and its first-order error scales with 1/substeps: on a 1600-state
   heat model BE needed 64 substeps to reach 2.8e-5 while BDF2 reached
   3.1e-6 with 4. v0.25.1 therefore replaced it with budgeted BDF2
   substeps. `implicit_euler_deviates_from_package_by` remains an
   informational diagnostic for Modelica integrators; the deployable
   decision uses `effective_relative_l2 = max_rel_l2 +
   reference_error_estimate` and vetoes when the estimate exceeds half
   the threshold, instead of mistaking truth error for ROM error.
5. **Dead input.** The synthetic fixture has one zero `B` column: it is
   listed in `dead_inputs`, gets `selected_order: 0` in `channels`, and
   does not dilute the metric.
6. **MAT v7.3 is refused with an export hint** (`A/B/C[/D][/E]` as `.npz`
   or MAT v5/v7) instead of a scipy `NotImplementedError` traceback.
7. **`projection="orth"` gives `E != I`.** `cond(E)` is checked (reject
   above 1e12) before the standard-form solve; a candidate that fails is
   reported with its error and the ladder continues.

## Provenance: where these cases sit in the project's knowledge map

The knowledge map is a project document and is NOT shipped with this skill;
the section numbers below are kept only so the cases can be traced back.

| Case | Knowledge-map location |
|---|---|
| S1 | §4 DMD/Koopman alternatives; §7.4 MGN transient rollout; §13 error accumulation |
| S2 | §6.3 field surrogate, §7.2/7.5 operator + geometry handling; §13 OOD on unseen airfoils |
| S3 | §5 AE-LSTM / latent dynamics territory if latent compression needed; §13 error accumulation over 2,238 frames |
| S4 | §6.2/6.3 one-shot field+trajectory surrogate; §8 PhysicsNeMo crash example |
| S5 | §9.3 PINN / BC-constrained data surrogate (physicsnemo-sym route) |
| S6 | §7.4/7.5 geometry-aware operator territory (DoMINO/Transolver); §12 "geometry variation" row; §13 OOD on unseen geometries |
| S7 | §13 "学会判断模型什么时候不能相信" - the advisor's N/A verdict branch (insufficient data) |
| S8 | §4 DMD/Koopman (Route C dynamics); §12 "transient/scalar table" row; §13 OOD - test segment outside training envelope |
| S9 | §6.2/6.3 field surrogate on geometry-varying surfaces; §7.2/7.5 geometry-aware operator handoff; §13 OOD on unseen wing shapes |
| S10 | §6.2/6.3 one-shot field+trajectory operator; §7.4/7.5 geometry variation with one-to-one nodes; §13 plastic localisation and extrapolation beyond the training envelope |
| S11 | §4 projection ROM (Krylov / IRKA); §12 "state-space matrices" row; §13 vendor-vs-open-source honesty |

## Open items

1. S2 (AirFRANS) metrics recovered from MLflow (4 batches). Remaining gap:
   reynolds/aoa eval jsons use a different schema, and aggregate
   inference-error stats for the final aoa model are not in the logs.
2. AirFRANS / TeslaModel3 / tfrecord readers are NOT covered by
   `scripts/linearity_check.py` (pyvista single-file assumption). Format
   adapters are a v0.3 item; the G1 gate should still be run on these
   datasets (steady aero: affine baseline is informative; crash frames:
   per-frame affine check after computing displacement fields).
3. Aggregate inference-error statistics for S4 are not logged by the
   inference script (per-run frame outputs only) - run evaluate_biw.py or
   diff predictions vs FE truth for quantitative inference errors.
4. Environment note: the training container (`pn-crash`) was rebuilt with
   **PhysicsNeMo PyPi 2.3.0**; other containers still pin 2.0.0. Version
   drift between containers is a G0 audit item going forward.
5. Norne PINO dataset/training remains open - the session's completed
   training was QUO-FEM qfem0034 (see S5), not Norne; EnKF/DA toolchain
   environment was checked and ready.
6. S10 built-in `geotransolver_crash` template has only been run on a
   synthetic two-sample VTP fixture. It still needs one short run on the
   real 376k-node SHIFT-Crash subset (dev machine) to confirm the
   `run(config)` contract, the float time stamps and the `time_index=all`
   layout against the hand-written entry it replaces.
7. S11 ran on the Simcenter ROM Builder 2404 demo containers. The `.red`
   reader expects the zip layout `project_config.json` +
   `project_data.json` + npz payload + `project_model.json`; other producer
   versions may differ. `state_space_audit.py` stops at G0 and lists the
   container entries when the layout is not recognised.
