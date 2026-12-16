# G2-POD - Classic POD + Surrogate: Selection Guide (Route B detail)

This is the detailed decision guide for Route B (POD + ML). The frame below
follows the **EZyRB** class decomposition - the cleanest engineering packaging
of classic POD + surrogate (repo: github.com/mathLab/EZyRB, tutorials in
`tutorials/tutorial-1..5.ipynb`).

## 1. The decomposition (think in these three slots)

```
ReducedOrderModel = Database + Reduction + Approximation
  Database       parameters + snapshots          (your FE/CFD runs)
  Reduction      fit/transform/inverse_transform (POD | AE | PODAE)
  Approximation  fit/predict                     (Linear | RBF | GPR | ANN | KNN/RNN)
Methods: fit() -> predict() -> test_error()   (test_error is part of the workflow!)
```

Any classic ROM surrogate fills these three slots; EZyRB just packages them.
The numpy-only linear basis we ship (G1) is the degenerate case:
Reduction = identity (or POD), Approximation = Linear.

## 2. Choosing the Reduction

| Reduction | When | Watch out |
|---|---|---|
| **POD** (default) | Linear or weakly nonlinear responses; field space well covered by snapshots | Fixed basis cannot cover strongly bent/multi-branch manifolds or large geometry changes |
| **AE** (nonlinear) | Manifold visibly curved; POD needs too many modes | Latent dims lose physical meaning; needs more data + training discipline (see G3 stability) |
| **PODAE** | Nonlinear manifold + higher-dim parameter space (AE compresses the field, POD compresses the latent coords) | Two stacked reductions - validate reconstruction before regression |

Rank selection: SVD decay of the train snapshots - pick r at the energy
knee (e.g. 99.9%), then **cross-validate r** (test_error vs r curve), never
just the energy threshold. If the G1 affine fit already passed, r = number
of inputs and the "approximation" is linear - do not over-engineer.

## 3. Choosing the Approximation

| Approximation | Use when | Strengths | Watch out |
|---|---|---|---|
| **Linear** | Response affine in parameters (G1 pass) | Exact for linear physics; our solid/box boom case | Fails on any nonlinearity |
| **RBF** | Few-to-moderate snapshots (tens-hundreds), smooth response | Exact interpolation, cheap, robust default for POD coefficients | Kernel/shape-parameter tuning; extrapolation degrades fast |
| **GPR / Kriging** | Small-n + need **uncertainty** | Predictive variance = built-in OOD signal | O(n^3); hyperparameter fit |
| **ANN (MLP)** | Many snapshots (1000+), nonlinear coefficient map | Scales, flexible | Needs G3 stability discipline (warmup/clip/LR) |
| **KNN / Radius neighbors** | Baseline / sanity floor / twin-case lookup | Zero training, trivial | Grid effect; never ship alone - use as baseline to beat |

Default ladder (cheap -> expensive): Linear -> RBF -> GPR -> ANN, picking by
`test_error` on the held-out set. Always keep the KNN baseline score in the
report - if your fancy model cannot beat KNN, the parameter sampling (not the
model) is the problem.

## 4. Validation protocol

- `test_error()` on held-out cases: per-field relative L2 (global + masked
  region), never only training residual.
- Small snapshot counts (<30): add leave-one-out error - EZyRB supports
  efficiency-oriented LOO; report LOO alongside.
- **multiROM / aggregation** (EZyRB tutorial-4): combine several
  Reduction+Approximation pairs and aggregate predictions - a cheap hedge
  when no single ROM dominates across the parameter domain.
- Compare all candidate combinations in one sweep (EZyRB tutorial-2 does
  exactly this on Navier-Stokes): Reduction x Approximation grid over
  {POD, AE} x {RBF, GPR, ANN, Linear, KNN}.

## 5. Minimal API sketch (EZyRB)

```python
from ezyrb import POD, RBF, Database, ReducedOrderModel
db = Database(params, snapshots)
rom = ReducedOrderModel(db, POD(rank=10), RBF())
rom.fit()
pred = rom.predict(new_mu)
err = rom.test_error()          # held-out relative error
```

The numpy-only equivalent for the exact-linear case (G1 pass) is the shipped
`scripts/linear_predict.py`: `fields = [1, (mu - mu_mean) / mu_std] @ B`,
with `B`, `mu_mean`, `mu_std` read from the `affine_basis.npz` that
`linearity_check.py` writes.

## 6. Tutorials index (grounded 2026-12)

| Notebook | Teaches |
|---|---|
| tutorial-1 | Build a simple ROM for a heat conduction problem (POD + RBF) |
| tutorial-2 | Sweep different Reduction x Approximation combos on Navier-Stokes 2D |
| tutorial-3 | Neural-Network Shifted POD (nnPOD) |
| tutorial-4 | Aggregation strategies: multiROM combining several ROM predictions |
| tutorial-5 | ANN vs RBF ROM comparison on a thermal dataset |

## 7. When to leave Route B

- POD needs too many modes (slow SVD decay) -> nonlinear/geometry-varying
  territory -> Route D (G3, PhysicsNeMo neural operators).
- Coefficients are easy but you need **error bounds / new mesh** -> Route F
  (pyMOR projection ROM, greedy sampling).
- Time-series evolution becomes the task -> Route C (PyDMD, or neural latent
  dynamics).
- UQ on parameters is the actual goal -> OpenTURNS (KL + PCE) on top of the
  same POD decomposition.
