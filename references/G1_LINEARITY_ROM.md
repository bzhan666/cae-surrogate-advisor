# G1 - Linearity & Classical-ROM Gate

**This gate exists because real projects waste weeks of GPU time training
neural surrogates on tasks that a least-squares basis solves exactly.**
Run it before recommending ANY neural architecture.

## Why it works

Linear PDE + linear BCs + loads that enter the system linearly in the
parameters => superposition holds => every field is an EXACT affine function
of the inputs:

```
field = baseline(intercept) + sum_k  basis_field_k * mu_k
```

The intercept absorbs constant effects present in every run (gravity,
ambient state). If the dataset was produced by such a solver, this relation
holds to solver precision - not approximately.

## Procedure

1. Build the design matrix on TRAIN only. Standardize the inputs with TRAIN
   statistics (`z = (mu - mu_mean) / mu_std`) and prepend the intercept:
   `A = [1, z]`. Standardization keeps the normal equations well-conditioned
   when inputs span orders of magnitude (Re ~ 1e6 next to an angle ~ 25).
   Columns with zero variance are constant effects: report them and let the
   intercept absorb them.
2. Report the numeric rank of `A`. `rank < n_col` means the inputs are
   collinear and some directions are unidentifiable - no model can learn
   them, and the fit is minimum-norm along those directions.
3. Accumulate the normal equations streaming case-by-case (memory-safe for
   million-node meshes): `C += outer(A_i, y_i)` with `y` the node-major
   `[N, cols]` field vector. Solve `B = lstsq(A^T A, C)` (minimum-norm, so a
   rank-deficient Gram matrix does not raise).
4. Evaluate on TEST (never touched by the fit): per-field relative L2,
   global and evaluation-mask region, plus derived quantities (von Mises)
   reported separately.
5. SVD spectrum of the mean-centered TRAIN snapshots (economy form
   `eig(Y Y^T)`): numeric rank, energy fraction of the top modes. This tells
   you whether a low-rank representation exists at all and how many modes POD
   would need. The scripts cache at most `--svd-max` (default 200) snapshots
   in float32.
6. Compare against the trivial baseline "predict the train mean field".

## Verdict thresholds (guidance, not law)

| Max per-field test relL2 (affine fit) | Verdict |
|---|---|
| N/A - no input varies, or n_train <= n_coefficients | No parametric surrogate is defined / the fit is underdetermined. Redirect (see `CASE_STUDIES_EXTENDED.md` S7); do NOT recommend training. |
| < 1e-3 | **Exact linear map. Ship the linear basis surrogate. STOP.** No neural training justified. |
| 1e-3 - 1e-1 | Mostly linear with pockets of nonlinearity -> linear model + residual model, or POD + ML regression (Route B) |
| > 1e-1, fast SVD decay | Nonlinear but low-rank -> POD + ML with nonlinear coefficient regression (Route B) |
| > 1e-1, slow SVD decay | Nonlinear and high-rank -> neural operator territory (Route D, continue to G2/G3) |

The verdict uses the **MAX over `field_arrays`, not the mean**: one field at
2e-3 next to two fields at 1e-6 must not be averaged into "exact". Derived
quantities are excluded from the verdict (see below).

Three guards that change how a number should be read:

- **Baseline.** If the fit does not beat the train-mean predictor, it
  explains nothing - suspect input rank/coverage before blaming nonlinearity.
- **Derived quantities.** von Mises is a norm of the tensor, so it is affine
  in the inputs only in special cases (e.g. proportional load patterns). A
  large derived error next to an exact tensor fit is expected, not a failure:
  predict the tensor and recompute the derived quantity downstream.
- **Geometry-varying datasets.** Nearest-neighbor resampling onto the
  reference point set adds its own error. `geometry_varying_linearity_check.py`
  reports the normalized match distance and flags the verdict as contaminated
  above `--match-tol` (default 0.05); treat the relL2 as an upper bound on the
  nonlinearity in that case.

Real-project reference points (re-measured 2026-12-11 on the v0.2 scripts,
RTX 3090 + physicsnemo 26.03 container, real scipy):

- solid boom (9 inputs): field relL2 ~ 1e-6 -> EXACT.
- box boom (4 inputs + gravity intercept, 112 train / 24 test): max per-field
  test relL2 U 1.98e-06 / S 1.66e-06 -> EXACT; train-mean baseline mean
  0.214 / max 0.568 (the fit beats the trivial predictor by ~5 orders of
  magnitude). Derived von Mises: **two different numbers depending on the
  paradigm** - recomputed from the predicted tensor ~1.2e-6 (deployment
  accuracy); fitted DIRECTLY as a linear target 2.6e-3 ~ 8.1e-3 (not affine -
  a norm of the tensor). The direct-fit value exceeds the 1e-3 threshold,
  which is exactly why derived quantities are excluded from the verdict.
- Ahmed body (8 geometry parameters, resampled; 60/15 subset): design matrix
  60x9, numeric rank 9, cond 13.9 -> NOT linear (max 1.54); match distance
  median 0.0052 / max 0.2214 > --match-tol 0.05, so the relL2 is an upper
  bound on the nonlinearity. Full-dataset run (408/50/50, v0.1 script): MEAN
  0.542, match max 0.2644 - mean vs max, not directly comparable.

## Scripts

| Script | Use |
|---|---|
| `scripts/linearity_check.py` | one fixed mesh for all cases; optional `derived` (von Mises from a 6-component tensor); `--audit`, `--svd-max`, `--thresh`, `--out` |
| `scripts/geometry_varying_linearity_check.py` | per-case meshes: bbox normalization + KDTree matching; `--audit`, `--match-tol`, `--svd-max`, `--thresh`, `--max-train`, `--max-test`, `--out` |
| `scripts/scalar_linearity_check.py` | scalar QOI tables (Simcenter `.data` XY, CSV/TSV): same standardized affine fit, max relL2 verdict, train-mean baseline and N/A checks; no mesh needed |
| `scripts/ansys_g0_audit.py` | auto-detects Ansys Twin Builder packages (Static ROM, Dynamic ROM, LPV, Thermal Model ID, Response Surface) and prints G0 facts (layout, ranges, POD spectrum, LOO) |
| `scripts/linear_predict.py` | consume `affine_basis.npz`: predict fields for new inputs, optionally write a VTU and compare against a truth file |

## Scalar QOI tables (no mesh)

Engine maps, efficiency curves and drag/lift tables use the same gate logic
with a different reader. `scalar_linearity_check.py` parses Simcenter ROM
Builder `.data` tables (`# Table format: XY` plus one comment line per
column), CSV/TSV headers, `;`-separated tables (with optional spaces) and
`//` header lines, fits `[1, z] -> outputs` on the train table and reports
per-output relL2 against the train-mean baseline. Zero/near-zero validation
outputs are reported with their absolute error and excluded from the
relative statistic. The basis file it writes (`scalar_basis.npz`) is
consumed by the same `linear_predict.py` (n_points = 1, one "field" per
output).

Reference: Siemens engine-map demo (4 inputs, 3 efficiencies, 15,102 train /
3,352 validation rows) -> max relL2 1.635e-1 -> NOT linear, matching the
official tutorial's move from RSM to NN/GPR. The quadratic/cubic response
surfaces drop the error to ~9.9e-2 / ~5.8e-2, so Route E should start with a
polynomial baseline and add a minimal-size (term-selected) higher-order
polynomial before a neural network - the demo's custom RSM got fewer
coefficients (44) than a full quadratic (45) while being more accurate.

`--audit` prints the G0 report (splits, mesh, fields, mask, per-input
extremes per split, numeric rank) and exits without fitting.

Basis file `affine_basis.npz`: `B` (float32, `[(1 + d_active), N * cols]`),
`mu_mean`, `mu_std`, and a JSON `meta` blob (field names/sizes, n_points,
affine flag, which input columns were active, derived specs, mask name).
The model is

```
field_hat = [1, (mu[active] - mu_mean) / mu_std] @ B
```

`linear_predict.py` implements exactly this and round-trips against a truth
VTU (expected mismatch: float32 rounding of the stored basis).

## Deployment form of a passing linear basis

- The fitted B IS the model: one dense matrix [(1+d), N*per_node].
- Wrap as `nn.Linear(d, N*per_node, bias=True)` for ONNX export
  (`torch.onnx.export` verified; beware framework export helpers that
  re-version the graph - always roundtrip-validate the ONNX output against
  the numpy reference).
- Inference = one matmul: sub-millisecond on CPU for ~500k outputs.
- Ship: weights (npz/pt/onnx) + predictor script + applicability domain.
  `linear_predict.py` is the numpy reference implementation.

## POD + ML ladder (when linear fails but spectrum decays)

If the affine fit fails but SVD energy decays fast (e.g. top-r modes hold
>99% energy with r << D), the field subspace is low-rank but the map
mu -> coefficients is nonlinear:

- Truncate POD basis Phi (train-fitted), project: a = Phi.T (y - y_mean)
- Regress mu -> a with RBF / Kriging / MLP (EZyRB implements exactly this;
  OpenTURNS adds Kriging/PCE with UQ)
- Reconstruct: y_hat = y_mean + Phi a_hat
- Report BOTH coefficient fit quality and reconstructed-field relL2.

## Tools

- numpy: `lstsq` / streaming normal equations (no extra dependency)
- sklearn: `TruncatedSVD` for the spectrum
- EZyRB: packaged POD + RBF/Kriging/ANN regression workflow
- pyMOR: projection ROM + greedy sampling planning (tells you which FE
  cases to compute next - useful for extending datasets on a budget)
- modred: classic POD/balanced truncation
- OpenTURNS: Karhunen-Loeve + polynomial chaos when UQ is required
- PyDMD: only when the task is time-series dynamics (Gate G2)
- Grounded tutorial index for ALL classical libraries (EZyRB/SMT/pyMOR/
  PyDMD/OpenTURNS/libROM/modred): `references/TUTORIALS_CLASSICAL.md`
