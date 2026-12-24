# Recommendation benchmark

`plan_training(route="AUTO")` is a function of three inputs: the data layout
(`cae_detection.detect`), the task intent (`scalar` / `field` / `both`) and,
for affine candidates, the G1 verdict. This table is the expected output for
every layout the advisor knows. It is enforced by
`cae_surrogate_advisor/scripts/tests/test_recommend.py`:

```bash
python cae_surrogate_advisor/scripts/tests/run_smoke_tests.py --only recommend
```

Two rules keep the test honest:

- Route feasibility is pinned to `feasible=True` for every route. Which model
  the data calls for must not depend on what happens to be installed;
  `gaps` and `missing_dependencies` carry the installation advice separately.
- The Ansys Twin Builder workshops are reference cases only. The advisor
  never calls Twin Builder. Their exports are used to check that the
  recommendation lands on the same model family as the official workbook and,
  where CHANGELOG.md records the numbers, that the open-source fit reproduces
  the official result.

## Official Twin Builder workshops (reference cases)

GetStarted 2022R2, Module 12 (Static ROM), Module 13 (Dynamic ROM) and Module
11 (Linear Transient ROM).

| ID | Case | `detect` kind | Intent | G1 | Route | Model / library | Official counterpart |
|---|---|---|---|---|---|---|---|
| WS12.1 | Linear static FEM | `twin_builder_static_package` | field | EXACT | **A** | affine field basis (numpy lstsq) | Linear Static ROM |
| WS12.2 | Pipe bend CFD | `twin_builder_static_package` | field | NOT_LINEAR | **B** | POD + RBF/Kriging (EZyRB) | Non-linear Static ROM (POD + response surface) |
| WS12.3 | Non-linear spring FEM | `twin_builder_static_package` | field | NOT_LINEAR | **B** | 1-3 POD modes + 1-D regression | Non-linear Static ROM |
| WS12.x | Static ROM, G1 not run | `twin_builder_static_package` | field | - | B | as above | - |
| WS12.4 | Response Surface DOE | `twin_builder_response_surface` | scalar | - | **E** | polynomial / Kriging / RBF (SMT) | Response Surface |
| WS12.4 | Response Surface DOE | `twin_builder_response_surface` | field | - | error | no route serves a field from a scalar table | - |
| WS13.1-13.3 | Dynamic ROM | `twin_builder_package` (dynamic) | scalar | - | **C** | ARX / polynomial NARX / DMDc (PyDMD) | Dynamic ROM |
| WS11.1 | Linear transient, TDVF | `twin_builder_package` (dynamic) | scalar | - | **C** | LTI state-space, modal fit | Linear Transient ROM |
| WS11.2 | LPV thermal | `twin_builder_package` (dynamic) | scalar | - | **C** | LPV convolution | LPV ROM |

Notes on the table:

- Route A is eligible only when `g1_verdict="EXACT"`. With NOT_LINEAR the
  candidates are `[B]` and the gap says that A was excluded by the verdict;
  without a verdict A is not considered either and the gap asks for G1.
  An explicit `route="A"` without EXACT is reported with `route_eligible:
  false` and is not silently accepted.
- A Static ROM package that is NOT_LINEAR is still a Static ROM package; the
  official non-linear Static ROM is POD plus a response surface, which is
  Route B, not an affine fit.
- Recorded open-source fits on the real workshop data (see CHANGELOG,
  v0.5/v0.9 and the Dynamic ROM entries): WS12.1 max test relL2 `1.151e-14`
  (LOO `1.380e-14`); WS12.2 affine test relL2 `7.115e-02` with 99.9% energy
  in 3-5 modes; WS12.3 affine LOO relL2 `2.106e+01` with 99.67% in one mode;
  WS12.4 per-output LOO `mode1=9.125e-04`, `mode2=5.376e-03`,
  `mode3=1.065e+00`; WS13.3 NARX max relL2 `7.85e-04`; WS11.1 LTI 6/6
  channels, max relL2 `6.64e-04`; WS11.2 LPV rolled the official 6001-step
  flow schedule.

## Knowledge map, section 12

Engineering selection table of the project knowledge map (a project
document that is not shipped with this skill; section 12), mapped to layouts
the advisor can detect. "Candidates" is the `candidate_routes` list inside
`intent_routing` after the G1 rule; the first feasible one is recommended.

| Engineering need | Layout (fixture) | Intent | G1 | Route | Candidates |
|---|---|---|---|---|---|
| Operating point -> drag / lift (GPR / Kriging / MLP) | `parametric_mesh_series` | scalar | - | **E** | E, B |
| Fixed mesh, full field (POD+MLP / FNO) | `mesh_files_dir` | field | EXACT | **A** | A, B, D |
| Fixed mesh, full field | `mesh_files_dir` | field | NOT_LINEAR | **B** | B, D |
| Fixed mesh, full field | `mesh_files_dir` | field | - | B | B, D |
| Geometry-varying series, field | `parametric_mesh_series` | field | - | **D** | D, B |
| Geometry-varying sample package | `mesh_dataset_split_dirs` | field | NOT_LINEAR | B (baseline) | B, D |
| Unstructured transient field (MGN) | `tfrecord_mgn_dataset` (directory or one shard) | field | - | **D** | D |
| Equations / matrices available (POD-Galerkin) | `state_space_lti` | scalar | - | **F** | F |
| Scalar table (`.data`, `.csv`, `.tsv`) | `simcenter_scalar_table` | scalar | - | **E** | E |
| Transient case directory | `openfoam_case` | field | - | **C** | C, D |

The remaining rows of the knowledge-map table (inverse problems, Bayesian
inference of material parameters, data assimilation, state estimation, the
full digital-twin loop) are not surrogate routes. They consume a forward
surrogate (A-F) as one component; this advisor stops at the trained,
validated, exported forward model and says so in every `manifest.json`
(`not_included`).

## Explicit routes

`route="A".."F"` bypasses the recommendation but not the verdict:

| Call | Result |
|---|---|
| `route="A"`, no verdict | `route: A`, `route_eligible: false`, gap asks for `g1_verdict='EXACT'` |
| `route="A"`, NOT_LINEAR | `route: A`, `route_eligible: false`, gap names the contradiction |
| `route="A"`, EXACT | `route: A`, `route_eligible: true` |
| `g1_verdict="MAYBE"` | error `unknown g1_verdict` |
| `route=""` | error `specify route after G1 verdict` |
