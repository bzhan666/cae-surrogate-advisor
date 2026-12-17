# Classical-ROM & Surrogate Libraries - Grounded Tutorial Index

Live-checked tutorial/example indexes for the libraries this skill routes to
(checked 2026-12). Classical libraries below; **the neural-operator
ecosystem (PhysicsNeMo: FNO/MGN/BSMS/Transolver/DoMINO/DeepONet) has its own
grounded index: `PHYSICSNEMO_EXAMPLES.md`**. EZyRB has a detailed guide:
`G2_POD_SURROGATE.md`.

## EZyRB (github.com/mathLab/EZyRB) - POD + surrogate in one package

Reference frame: `ReducedOrderModel(Database, Reduction, Approximation)`;
Reduction = POD / AE / PODAE; Approximation = RBF / GPR / ANN / Linear /
KNN / RadiusNeighbors; workflow = fit() -> predict() -> test_error().

| Tutorial | Teaches |
|---|---|
| [tutorial-1](https://github.com/mathLab/EZyRB/blob/master/tutorials/tutorial-1.ipynb) | Simple ROM for heat conduction (POD + RBF) - best first read |
| [tutorial-2](https://github.com/mathLab/EZyRB/blob/master/tutorials/tutorial-2.ipynb) | Sweep Reduction x Approximation combos on Navier-Stokes 2D - do your method selection exactly like this |
| tutorial-3 | Neural-Network Shifted POD (nnPOD) |
| tutorial-4 | multiROM: aggregate several ROM predictions |
| tutorial-5 | ANN vs RBF ROM comparison on a thermal dataset |

## SMT (github.com/SMTorg/smt, ONERA) - surrogate + UQ + optimization toolbox

| Tutorial | Relevance to CAE field surrogates |
|---|---|
| [`tutorial/PODI/SMT_PODI_tutorial.ipynb`](https://github.com/SMTorg/smt/blob/master/tutorial/PODI/SMT_PODI_tutorial.ipynb) | **PODI = POD + Interpolation with global/local basis - SMT's built-in field ROM**, directly the Route B workflow |
| PCE notebooks | Polynomial chaos + Sobol indices (UQ on parameters) |
| `MultiFi/SMT_MFK_tutorial.ipynb` and variants | **Multi-fidelity GP** (coarse mesh vs fine mesh!), nested/non-nested DOE, adaptive sampling |
| `SBO/` EGO notebooks | Bayesian optimization - budget-efficient FE sampling |
| `Misc/SMT_ExpandedLHS.ipynb` | LHS sampling for DOE design |
| advanced ones | moved to `SMTorg/smt-use-cases` (airfoil PODI application, aeroelasticity kernels) |

## pyMOR (docs.pymor.org) - projection MOR framework

| Resource | Relevance |
|---|---|
| [docs.pymor.org "Getting started"](https://docs.pymor.org/latest/getting_started.html) + demo gallery | POD, greedy reduced basis, instationary problems; also **neural-network ROM reductors** |
| arXiv paper "Data-Driven Model Order Reduction with pyMOR" | Formal overview of the algorithm menu |
| GitHub `docs/` is the Sphinx SOURCE tree - read rendered docs at docs.pymor.org instead | |

Use pyMOR when you need projection ROM theory, error estimators, greedy
sampling planning, or FEM-toolkit bindings (FEniCS/deal.II wrappers).

## PyDMD (github.com/PyDMD/PyDMD) - DMD/Koopman family, 20 tutorials

| Tutorial | Relevance to CAE dynamics |
|---|---|
| [tutorial-1](https://github.com/PyDMD/PyDMD/tree/master/tutorials/tutorial1) / [tutorial-2](https://github.com/PyDMD/PyDMD/tree/master/tutorials/tutorial2) | Basic + advanced DMD on real data - first read |
| tutorial-3 (MrDMD) | Multi-resolution DMD for **transient phenomena** (crash-like signals) |
| tutorial-5 (FbDMD) | Forward-backward DMD for CFD model analysis |
| tutorial-6 (HODMD) | Higher-order DMD on scalar time series |
| [tutorial-7](https://github.com/PyDMD/PyDMD/tree/master/tutorials/tutorial7) (DMDc) | DMD **with control** - fits actuated systems (cylinder flows) |
| tutorial-9 (SpDMD) | Sparsity-promoting mode selection |
| [tutorial-10](https://github.com/PyDMD/PyDMD/tree/master/tutorials/tutorial10) (**ParametricDMD**) | **Parametric DMD - the surrogate version of DMD** |
| tutorial-15 (PiDMD) | **Physics-informed DMD** (manifold enforcement) |
| tutorial-17 (EDMD) / 18 (LANDO) | Koopman nonlinear extension / nonlinear system modeling |
| tutorial-20 (mrCOSTS) | Multi-scale decomposition of real noisy data |

## libROM (LLNL, github.com/LLNL/libROM) - parallel projection ROM + DMD (C++/MPI, MFEM-based)

Pick by goal; all examples support high-order FEM and MPI-parallel meshes:

| Example family | Teaches |
|---|---|
| Global pROM (Poisson, linear elasticity, grad-div, eigenproblem, DG advection) | offline/merge/online phases of projection ROM; parametrized by RHS or material (e.g. Poisson ratio nu sweep for elasticity - closest to the boom task) |
| **Greedy local pROM** (physics-informed greedy sampling + local ROM interpolation) | The sampling-planning pattern for extending FE datasets within budget |
| Hyper-reduction (DEIM / S-OPT / EQP on mixed nonlinear diffusion; LaghosROM) | Cutting online cost of nonlinear terms (EQP reached 180x speedup) |
| DMD + **parametric DMD** (heat conduction) | DMD as surrogate incl. parameterized ICs |
| Optimal control (parametric DMD + differential evolution) | ROM-in-the-loop optimization |

Use libROM when the FOM is MFEM-based, the mesh/problem is large enough to
need MPI, or you want greedy local ROMs; use pyMOR/EZyRB for pure-Python
workflows.

## OpenTURNS (openturns.github.io) - UQ framework with field surrogates

Examples sections (docs "Examples" index, v1.28):
- **Surrogate modeling: linear regression / polynomial chaos / Gaussian
  process regression / Fields surrogate models** <- the field-ROM entry
- Design of experiments, Reliability, Sensitivity analysis, Calibration
- Stochastic process modeling + Karhunen-Loeve decomposition

Use when the deliverable is UQ (distribution of responses over uncertain
parameters), not just a point predictor.

## Selection cheat-sheet (which library first)

| Need | First library | Then |
|---|---|---|
| Exact-linear map found (G1 pass) | numpy lstsq (ship basis) | wrap ONNX |
| POD + regression of coefficients | **EZyRB** (or SMT PODI) | OpenTURNS for UQ |
| Formal projection ROM + error estimators + greedy FE planning | **pyMOR** | libROM (parallel/large) |
| Transient dynamics / modal decomposition | **PyDMD** | libROM DMD (parallel) |
| Scalar engineering outputs + UQ + optimization | **SMT** / OpenTURNS | |
| Large parallel FEM FOM (MFEM) | **libROM** | pyMOR (Python alternative) |
| Nonlinear/high-rank fields, geometry-varying | **PhysicsNeMo** (neural operators - see `PHYSICSNEMO_EXAMPLES.md`) | |
