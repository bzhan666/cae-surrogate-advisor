---
name: cae-surrogate-advisor
description: >
  Use when the user asks to evaluate whether simulation/CAE/CFD/FEA data can
  be used to build a surrogate model or ROM, asks which open-source algorithm
  fits their data, or requests a deterministic local baseline or portable
  model package. Typical triggers include: "can I replace this CFD run with a
  surrogate?", "which ROM should I use for this data?", "compare against Twin
  Builder ROM", "build a portable surrogate model". Do NOT use for real-time
  sensor data ingestion, online state estimation, or full digital twin
  runtime setup.
license: Apache-2.0
metadata:
  author: internal
version: 0.29.0
  tags: [cae, surrogate, rom, lti, lpv, data-audit]
---

# CAE Surrogate Advisor

Audit finished simulation data before recommending a surrogate. Run the cheap
linearity/superposition gate first, then route to a classical ROM/surrogate or
neural operator. The final deliverable is a loadable open-source surrogate model
package with inference, metadata and validation evidence. This is not a digital
twin runtime and does not add live data, state estimation, online calibration or
drift monitoring.

## Use MCP first

When the `cae-surrogate-advisor` MCP server is available, use its compact
tools instead of recreating commands:

| Tool | Use |
|---|---|
| `env_probe` | installed Python libraries, feasible routes (native or Docker image), GPU/solver availability |
| `g0_audit` | identify and inventory a CAE package |
| `g1_linearity` | run static affine/superposition or scalar/static-ROM gates |
| `convert_format` | audit/convert CGNS, TFRecord, d3plot |
| `plan_training` | route-specific open-source implementation plan; pass `g1_verdict` (gates Route A), `task_intent`, and optionally `dataset_kind` / `output_cols` when the caller knows the layout |
| `scaffold_training` | write a Route D job directory; never start training |
| `run_training` | explicitly start a scaffolded Route D job (asynchronous; native or PhysicsNeMo Docker image) |
| `job_status` | poll a Route D training job or a Route F fit job; log tail, `progress`, and for a finished F fit the result plus `package_dir` |
| `cancel_training` | stop a running Route D / Route F job and mark it cancelled |
| `import_fit_result` | package a finished Route D checkpoint as `neural_operator` |
| `fit_surrogate` | fit routes A/B/C/E from a dataset directory, route F from a state-space input, and export; `wait=False` runs a long F fit as a detached job |
| `export_surrogate` | package an existing fit result; optional ONNX/PyTorch graphs |

All MCP tools default to **compact output** for token efficiency. Pass
`response_format="report"` only when a failure needs diagnosis or the user
asks for raw evidence.

The same Route D and Route F job functions are importable without the MCP SDK
for training containers and scripts: direct module calls return `{"error": ...}` dicts,
while MCP calls adapt them to `ToolError`. See `HANDOFF.md` for the contract
and the per-platform detach behaviour.

For routes A/B/C/E/F, `plan_training` returns `commands.mcp`, a ready
`fit_surrogate` call, plus `executable: true` and `reference_tutorials`.
Route D ships **no built-in trainer**. `plan_training` returns
`model_recommendation` (data shape + candidate families + official example
hints); `commands.mcp` is a `scaffold_training` call that becomes runnable
only after the user confirms a model family and a project
`training_entrypoint` is supplied. `commands.docker_argv` /
`commands.native_argv` are argument lists, never shell strings.
`route_feasibility["D"]` reports `feasible_native` and `feasible_via_docker`:
Docker is the official PhysicsNeMo path, so `execution_mode` is `docker` only
when the daemon answers and the image is already pulled; `runner="auto"` runs
Docker and never pulls or silently falls back to native; `runner="docker"` is
the explicit pull path; `runner="native"` is an explicit development fallback.
With `params="time_index=all"` every field of every VTP sample must share the
same time steps and one point count; the scaffold refuses the job and names
the sample and the field behind each difference.
Route F takes a state-space input instead of a dataset directory: a `.mat`
(A/B/C[/D][/E]), a `.npz` (dense or CSR triplets) or a Twin Builder ROM
Builder `.red` container; a sibling `.red` in the same directory is attached
as the vendor baseline. `g0_audit` reports the order, `E` form, dead inputs
(zero `B` columns) and the vendor ROMs; `fit_surrogate(route="F")` scans
Krylov and IRKA projections (`params method=krylov|irka|both, orders=...`),
validates every candidate against the full-order step response, simulates
the vendor `.red` ROM for comparison and exports npz + Modelica (+ ONNX /
torch). The default horizon is `6 / |slowest pole|` with `dt = T_end / 600`.
Large systems: run the fit as a job (`wait=False`, `timeout=0`,
`output=<job dir>`) so the truth budget (`truth_budget_seconds`, default
900 s for a job) is not bounded by a tool-call timeout; poll `job_status`
for `progress.phase` and read `package_dir` when it finishes.
`env_probe` performs network access only when
`check_discover=True`.

## Gate order

1. **G0 audit**: format, layout, units, channels, time grid, producer split,
   input coverage, missing data, and extrapolation risk. See
   `references/G0_DATA_AUDIT.md`.
   **Task intent (required answer, not a numbered gate)**: between G0 and G1,
   fix `task_intent` to `field`, `scalar` or `both`. When `g0_audit` returns
   `task_intent_required: true` (the data carries both field files and
   per-sample QOI), ask the user which deliverable is required instead of
   assuming. Default to `scalar` only when the data has no field files or the
   user asked for metrics, and pass `task_intent` explicitly to
   `plan_training` so the route serves the deliverable.
2. **G1 linearity/superposition**: fit on train only, evaluate on the producer
   validation split, report max per-field/per-output error and train-mean
   baseline. See `references/G1_LINEARITY_ROM.md`.
3. **G2 route**: pass the G1 verdict as `plan_training(g1_verdict=...)`; A
   (exact linear basis) is eligible only for `EXACT`, otherwise AUTO
   recommends B (POD + surrogate) and says why A was skipped. C dynamic ROM /
   ARX / DMD; E scalar response surface; F projection ROM. The expected
   route for every known layout is `references/RECOMMENDATION_BENCHMARK.md`;
   rules in `references/G2_ROUTE_SELECTION.md`. When the layout is regular
   but not recognised by the heuristic, pass `dataset_kind` (one of the
   kinds `g0_audit` reports) and, for scalar tables, `output_cols`; the
   result records `detection_source: "parameter"` and still cross-checks
   the detected layout, flagging a disagreement.
4. **G3 neural route (Route D)**: when data characteristics indicate that
   classical routes are not a good fit, follow this fixed sequence:
   a. `plan_training` returns `model_recommendation.data_shape` and a short
      candidate list with official PhysicsNeMo example hints. These are
      hints, not an authoritative recommendation.
   b. Run the `physicsnemo-discover` skill to get a live-grounded model /
      datapipe / example menu for the data shape. If it is unavailable, fall
      back to `references/PHYSICSNEMO_EXAMPLES.md` plus live file inspection
      and mark the result **unverified**.
   c. Present at most four candidates to the user with why each fits and
      what entrypoint it needs; ask the user to confirm one model family.
      Do not scaffold or start training before that confirmation.
   d. Route D has **no built-in trainer**. Adapt the confirmed official
      PhysicsNeMo example into a project `training_entrypoint` that writes
      `checkpoint.pt`, `architecture.json` and `metrics.json`, then call
      `scaffold_training(architecture=<confirmed family>,
      training_entrypoint=<file>)`.
   e. Run in the official PhysicsNeMo Docker image:
      `run_training(runner="docker")` (or `runner="auto"` when the image is
      already local; auto never pulls). See `references/G3_NEURAL_ARCHITECTURE.md`.
5. **G4 acceptance**: held-out error, peaks, phase/stability, deployment
   format, latency, and applicability domain. See
   `references/G4_TRAINING_DISCIPLINE.md`.

## Execution paths

- Static ROM / Response Surface: `g1_linearity.py`.
- Dynamic ROM: `route_fits/fit_dynamic_rom.py` (training-only model zoo: ARX
  and polynomial NARX; leave-one-learning-scenario-out selection). Reference
  data: Twin Builder exports, used only as fixtures and comparison baselines.
- LTI/TDVF: `route_fits/fit_lti_state_space.py` (parsimonious exponential
  modal fit).
- LPV: `route_fits/fit_lpv.py` (causal convolution plus local diagonal
  state-space interpolation; report both stability/error evidence).
- LPV guard: report scheduling extrapolation and leave-one-parameter-out
  uncertainty before deployment.
- Vendor headers: `loaders/official_rom_header.py`.
- Embedded AEDT datasets: `loaders/twin_builder_exports.py`.
- Unified MCP dispatch: `fit_surrogate`. Routes A/B/C/E run a per-route
  subprocess fitter and export immediately. Route D is an explicit
  asynchronous job after the model family is confirmed and an entrypoint
  exists: `plan_training` -> `physicsnemo-discover` -> user confirms model ->
  `scaffold_training(architecture=..., training_entrypoint=...)` ->
  `run_training(runner="docker")` -> `job_status` -> `import_fit_result`
  (`runner="auto"` runs an already-pulled PhysicsNeMo Docker image and never
  pulls; `runner="docker"` may; `runner="native"` is an explicit development
  fallback); Route F runs the projection fitter on a state-space
  input (`.mat` / `.npz` / `.red`), synchronously by default or - for the
  long truth rollout of a large system - as a job:
  `fit_surrogate(route="F", output=<job dir>, wait=False, timeout=0)` ->
  `job_status` -> `package_dir` (the job exports the package itself; no
  import step). The truth budget is `truth_budget_seconds=` when given, else
  half of a synchronous call's `timeout`, else 900 s for a job
  (`truth_budget_rule`). Without `output`, a successful synchronous
  fit is kept in a temp directory and flagged `cleanup: "caller"`; the caller
  decides whether to keep or remove it.
- Unified CLI: `run_rom_case.py` (detect, fit, compare, export).
- Portable deliverable: `export_surrogate_package.py` (model, inference,
  metadata, validation and reports). LTI additionally retains a Modelica block.
  `--export-formats onnx,torch` adds validated derived graphs under `export/`.
- Standalone derived export: the `export_surrogate` MCP tool accepts any
  array-only fit-result contract without going through `fit_surrogate`.

## Route selection and model discovery

See `references/ROUTE_AND_DISCOVERY.md` for route selection rules and
PhysicsNeMo model discovery policy (mandatory delegation to
`physicsnemo-discover` for Route D, with an explicitly unverified fallback and
a user confirmation gate).

## References loading guide

Read only the references needed for the current question. Use
`references/REFERENCES_LOADING.md` as the single-source intent-to-reference
map.

Keep detailed explanations, case studies, and roadmap text out of the context
unless the user asks for diagnosis or method selection.

## Report contract

End with: data audit, gate numbers, route, implementation, risks, and next
action. State `task_intent` (field/scalar/both) next to the route and, when
it was assumed rather than confirmed, say so. Include units and evaluation
region. For vendor comparisons, retain
vendor metric names (`relErr`, `maxAbs`) separately from open-source metrics
(`relL2`, `RMSE`, `max_abs`); do not imply identical definitions.

## Hard rules

- Never skip G1 for a new surrogate route.
- Never select a route before `task_intent` is recorded (field, scalar or
  both); when ambiguous, ask the user. `recommended_route` from `g0_audit` is
  a data-shape hint, not a task decision.
- Never re-split producer data randomly.
- Never call `run_training` unless the user explicitly asked to train;
  planning and scaffolding never start a process. Never launch commercial
  solvers.
- Route D has no built-in trainer: confirm one model family from
  `physicsnemo-discover` candidates with the user, adapt the official example
  into `training_entrypoint`, and run it in the PhysicsNeMo Docker image
  (`runner="auto"`/`"docker"`); `runner="native"` is an explicit fallback.
- Model selection must not tune on the final validation split.
- Do not report rank-deficient or diverged fits as measurements.
- For Dynamic model selection, use learning scenarios only; if the final
  rollout diverges, mark the model non-deployable instead of shipping its
  error as evidence.
- Always state validation split, units, and extrapolation risk.
- Keep the boundary at a trained surrogate model package. Do not expand into a
  digital twin runtime unless the user explicitly asks for a separate system.
