# Case Study - Boom Surrogate Project (evidence base)

The empirical numbers cited throughout this skill come from one project:
linear-elastic static FEA surrogates for an excavator boom, produced by
CalculiX, delivered as per-case loads + full-field VTU. Two datasets,
four neural architectures, one decisive linear-basis discovery. Unless marked
otherwise, numbers below are test-set means over independent test splits; the
G1 table reports max-per-field figures from the v0.2 re-measurement.

## Dataset A - solid boom

- Fixed mesh 58,478 nodes (35,248 C3D10), fixed pose, no gravity.
- Inputs: 9 force components (3 interfaces x 3 directions), numeric rank 9.
- Splits 128/16/16 (producer manifest; load-matrix rank 9 per split).

## Dataset B - box-section boom (same solver pipeline, new geometry)

- Fixed mesh 192,593 nodes (105,718 C3D10), fixed pose, **gravity 77.5 kN
  included in every run** (=> affine intercept required).
- Inputs: 4 components (stick-cylinder axial force + stick-pin 3 forces);
  boom-cylinder is a spring support, NOT an input.
- Splits 112/24/24; evaluation mask `far_field_mask` (90 mm connection
  neighborhoods excluded).

## Gate G1 results (affine least-squares fit on train, evaluated on test)

| Dataset | Test relL2 U / S (max per field, v0.2 re-measurement) | von Mises, RECOMPUTED from predicted tensor | Verdict |
|---|---|---|---|
| A solid | ~1e-6 / ~1e-6 | ~1.2e-6 | EXACT linear map (9 basis fields) |
| B box | 1.98e-6 / 1.66e-6 | ~1.2e-6 | EXACT affine map (gravity intercept + 4 basis fields) |

Peak error (recomputed paradigm): ~0% on both datasets (B: peak vm
636,933,761 vs 636,933,497 Pa = 4e-7 relative).

**Two different von Mises measurements - do not conflate them:**

| Paradigm | What it measures | Box boom value |
|---|---|---|
| **Recompute downstream**: vm(predicted tensor) vs vm(true tensor) | deployment accuracy - predict the tensor, recompute the norm | **~1.2e-6** (the table above; smooth norm, error tracks the tensor) |
| **Direct fit**: affine basis regressed ONTO the vm field itself | "can vm be a linear surrogate TARGET?" | **2.6e-3 ~ 8.1e-3** (v0.2 `derived` gate) |

The direct-fit number is larger because vm is a NORM of the tensor - not
affine in the inputs unless load cases are proportional. This is exactly why
the v0.2 gate reports derived quantities separately and excludes them from
the verdict: at 8.1e-3 > the 1e-3 threshold, including vm-as-target would
flip this exactly-linear dataset to "NOT linear". Deployment guidance:
**predict the tensor, recompute von Mises downstream** (~1e-6); only treat
vm as a direct surrogate target if its direct-fit number is small.

Both datasets ship a linear basis surrogate: one matmul, ~1 ms CPU per case,
ONNX-exported and roundtrip-validated. Total GPU time saved by discovering
this before neural training: all of it.

## Neural architecture comparison (Dataset A, pre-linear-discovery)

Identical pipeline: per-case physical relative-error loss, hard Dirichlet
enforcement, per-case-table acceptance.

| Model | Params | Train cost | U relL2 (global/struct) | S relL2 | von Mises relL2 | Peak error |
|---|---|---|---|---|---|---|
| MGN v1 (11-feat, 2.33M) | 2.33M | ~5.5 h | 0.700 / 0.622 | **0.159** | **0.152** | **-7%** |
| MGN v2 (+dist feats, 6.24M, 290 ep) | 6.24M | ~10 h | 0.698 / **0.587** | 0.191 | 0.165 | -9% |
| Transolver (2.56M) | 2.56M | ~1.5 h | **0.680 / 0.524** | 0.846 | 0.705 | -81% |
| GeoTransolver (8.78M) | 8.78M | 2 failed runs | ~0.85-0.92 | ~1.0 (collapsed) | ~0.99 | — |
| Linear basis (G1) | — | seconds, CPU | ~0 / ~0 | ~0 | ~0 (recomputed from tensor) | ~0% |

## Lessons extracted (and where they live in this skill)

| Lesson | Skill location |
|---|---|
| Affine/superposition gate BEFORE any neural training | G1 |
| Gravity/constants => intercept/baseline field | G1, G4 |
| Pooled z-score MSE fails under cross-case magnitude variance; per-case relative loss fixes it (U 1.4 -> 0.71) | G4 §1 |
| Hard Dirichlet enforcement identical in train/val/export | G4 §1 |
| Stress = local quantity -> GNN; displacement = integral -> global attention; slice attention kills hotspots | G3 §2 |
| Experimental attention model training collapse (S head frozen at 1.0, loss spikes to 60) + stability checklist | G3 §4, G4 §5 |
| CosineAnnealingLR recursive resume pins LR at eta_min | G4 §2 |
| Interleaved [N*9] layout slicing bug producing absurd "U relL2" | G4 §5 |
| Plateau monitoring with best-checkpoint protection and decision logs | G4 §3 |
| Perturbation data under-covering lateral directions doubles-triples off-nominal error | G2 sampling discipline |
| ONNX roundtrip validation; framework export helper corrupted the graph once | G4 §4 |
| Nonlinear-regime applicability documentation (Ts sign, pose changes, cylinder anchor movement) | G0, G2 |

## Reproduction artifacts

Training/eval/monitoring scripts and full decision logs live in the project
workspace (`boom_mgn/`): preprocess -> dataset -> train/evaluate/export ->
bench, plus `linear_baseline.py` / `box_linear_baseline.py` (the G1 gate
implementations) and `monitor_decisions*.log` (plateau-stop audit trails).
