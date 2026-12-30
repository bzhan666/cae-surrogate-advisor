# CAE Surrogate Advisor

Open-source surrogate model builder for CAE/CFD/FEA data.

## Scope

1. Data feasibility audit and algorithm routing
2. Local deterministic open-source fitting
3. Validation and vendor comparison evidence
4. A loadable surrogate model package with inference and metadata

Intentionally excludes: live data ingestion, state estimation, online
calibration, drift monitoring, and a full digital twin runtime.

## Routes

| Route | Method | Primary library | MCP execution entry |
|-------|--------|----------------|---------------------|
| A | Exact affine/linear basis | numpy lstsq | `fit_surrogate` |
| B | POD + surrogate (RBF/Kriging/MLP) | EZyRB | `fit_surrogate` |
| C | Dynamic ROM / ARX / DMD (reference data: Twin Builder exports, used only as fixtures and comparison baselines) | PyDMD | `fit_surrogate` |
| D | Neural operator (family confirmed via physicsnemo-discover) | PhysicsNeMo | `scaffold_training` -> `run_training` -> `import_fit_result` |
| E | Scalar response surface | SMT | `fit_surrogate` |
| F | Projection ROM (Krylov / IRKA) on a state-space input | scipy (pyMOR for IRKA) | `fit_surrogate` |

Route selection is data-driven, not priority-ordered. Route D is a valid
primary recommendation for geometry-varying / high-rank / strongly nonlinear
datasets. Route D model discovery is a mandatory sequence: `plan_training`
returns `model_recommendation` hints, `physicsnemo-discover` live-verifies
the menu (fallback: the static index, explicitly unverified), and the user
confirms one model family before a training entrypoint is adapted.

The same package can carry more than one deliverable. `g0_audit` reports
`capabilities` (field surfaces vs scalar QOI) and sets `task_intent_required`
when both are present; record the intent (`field`, `scalar` or `both`) before
G1 and pass it to `plan_training(task_intent=...)`, which then only proposes
routes able to produce that artifact. A missing intent is assumed `scalar`
and flagged `intent_assumed: true`.

## MCP tools (12)

`env_probe`, `g0_audit`, `g1_linearity`, `convert_format`, `plan_training`,
`scaffold_training`, `run_training`, `job_status`, `import_fit_result`,
`cancel_training`, `fit_surrogate`, `export_surrogate`

## Fitting

`fit_surrogate(route=..., data_dir=...)` runs the matching route fitter in a
subprocess, so the MCP process never imports EZyRB, PyDMD, SMT or pyMOR, and
exports the result immediately. Without `output` the fit is written to a
temporary directory and flagged `ephemeral: true, cleanup: "caller"`: a
successful fit is a deliverable and is not deleted by the server; a failed
one is removed automatically and reported with `cleanup: "server"`. Datasets
follow one layout:
`train/inputs.csv + outputs.csv (+time.csv)` or `samples.npz`, an optional
`validation/` directory, and `inputs.json`, `outputs.json`, `ports.json`.
`scripts/loaders/twin_builder_exports.py` converts producer exports to this
layout. Route F takes a state-space input instead of a dataset directory
(see below); Route D runs through the explicit job flow below.

Route E fits one scalar column per call. On a table with several output
columns (`outputs.dat` / `outputs.csv`), pass
`params="output_col=<name or 0-based index>"` and call once per column; without
it the call fails with `details.output_columns`, `fits_required` and an
example. `plan_training(route="E")` pre-fills the first column. Like Route C,
Route E reports `selected_deployable` (`deployable_rel_l2`, default 0.05)
from the held-out split, or from an exact leave-one-out when no validation
split exists; a surface above the threshold is `status: "not_deployable"`.

Field packages carry a reference mesh when the dataset has one: a
`build_field_dataset.py` dataset ships `reference_mesh.npz` (bbox-normalized
`points`, physical `points_raw`) and `ports.json` records it; the fit copies
the coordinates into `model/selected_model.npz` (`mesh_points`,
`mesh_points_raw`) and `metadata/manifest.json` reports
`mesh.status: included`. Datasets without a mesh (tables, Twin Builder
packages) report `mesh.status: not_available` with the reason; connectivity
is never included.

## Route D jobs

Routes D and F are the only routes that start a process, and only when the
caller explicitly invokes `run_training` or `fit_surrogate(wait=False)`.
Planning, scaffolding and synchronous fits never leave a process behind;
Route F fit jobs reuse the same job layer (*Route F fit jobs* below).

1. `plan_training(route="D")` returns `model_recommendation` (data shape,
   candidate model families, official PhysicsNeMo example hints, and
   `builtin_templates: []`). Route D ships **no built-in trainer**: after
   `physicsnemo-discover` and user confirmation, adapt the official example
   into a project `training_entrypoint`, then call
   `scaffold_training(data_dir, output, architecture=<family>,
   training_entrypoint=<file>)`. `scaffold_training` writes `config.json`, a
   generated `train.py`, `requirements.txt` and `job.json`; `architecture`
   records the confirmed family label and `auto` is rejected. With
   `params="time_index=all"` every field of every sample must carry the same
   time steps and one point count; `scaffold_training` refuses the job and
   names the sample and the field behind each difference (`precheck_timeout`
   caps the scan). A job without `training_entrypoint` is refused. The job
   `README.md` documents the `config.json` schema and a minimal `run(config)`
   entrypoint.
2. `run_training(job_dir, wait=False, runner="auto", docker_gpus="all")` starts
   `train.py` as a detached subprocess and returns its pid. Docker is the
   official PhysicsNeMo path: `runner="auto"` runs inside the PhysicsNeMo
   image `nvcr.io/nvidia/physicsnemo/physicsnemo:26.03` only when the image
   is already pulled and never pulls or silently runs natively; a missing
   image or daemon is an error naming `docker pull ...`. `runner="docker"`
   writes `config.docker.json` (job at `/work`, data read-only at `/data`)
   and may pull; `runner="native"` is an explicit development fallback.
   `job.json` records the chosen `runner` (image, container, gpus).
   `import_fit_result` and `cancel_training` follow the recorded mode.
   A job left `running` by a dead process is finalized and restarted in the
   same call. `wait=True` blocks up to `timeout` seconds and does not kill
   the job on expiry.
3. `job_status(job_dir)` reports state, process liveness and a log tail, and
   finalizes a stale job whose process is gone. Liveness compares the pid
   creation time, so a reused pid cannot keep a dead job `running`. When the
   entrypoint writes `progress.json`, the payload carries `epoch_time_s` and
   the projected total `projected_total_s = epoch_time_s * epochs`. On a
   Route F fit directory it also returns `fit` (the fit result, compact or
   `report`) and, once finished, `package_dir`.
4. `cancel_training(job_dir, timeout=10, force=False)` stops a live job
   (Route D training or Route F fit) and marks it `cancelled`; an
   already-exited job is finalized instead. When
   the job's `pid_create_time` is unknown the pid cannot be verified, so
   the call refuses unless `force=True` accepts the recycled-pid risk.
5. `import_fit_result(job_dir, output)` runs the importer in a subprocess and
   writes a `neural_operator` package: `model/checkpoint.pt`,
   `model/architecture.json`, `model/selected_model.json`, plus a standalone
   `inference/load_model.py` and `inference/predict.py` that depend only on
   torch and numpy. Route D directories only: a Route F fit directory is
   refused because the fit already exported its package.

`env_probe` reports whether Docker is usable (`docker.status`, local
PhysicsNeMo images, `docker_note`) and `route_feasibility["D"]` splits into
`feasible_native` / `feasible_via_docker`; pass `refresh_docker=True` after
starting Docker Desktop or pulling the image. `execution_mode` is `docker`
only when the daemon answers and the image is local (the official path);
native is reported for the explicit `runner="native"` fallback only. On Linux
a container writes `/work` as root, so files it produces may need `chown` for
the host user.

The training entrypoint implements `run(config)` or `main(config)` and writes
`checkpoint.pt`, `architecture.json` (`builder: "module:factory"`, input and
output schemas, optional input ranges and example input) and `metrics.json`
(`deployable: false` marks a non-deployable model) into the job directory.
The generated runner records `completed`, `not_deployable` or `error` in
`result.json`. `run_training` removes a stale `result.json` before starting,
so a failed retry cannot look completed. The MCP process itself never imports
torch.

`import_fit_result` keeps `status: "not_deployable"` even when the model
builder fails, and reports the failure separately as `builder_error`;
`HANDOFF.md` lists every return key of the four Route D tools.

Route D has one implementation with two calling contracts: direct module
calls return `{"error": ...}` dicts (Linux training containers, scripts and
tests), while MCP tool calls adapt the same dict to `ToolError`. A PhysicsNeMo
container needs torch but not the MCP SDK, so the direct path is a production
path; `HANDOFF.md` records the contract and the per-platform process model
(POSIX new session; Windows `DETACHED_PROCESS | CREATE_BREAKAWAY_FROM_JOB`
with fallbacks, recorded in `job.json`).

A fit that completes but fails its validation gate returns
`status: "not_deployable"` with `export_skipped_reason`; only `status: "ok"`
means a validated package was exported.

## Route F fit jobs

A long Route F fit (the full-order truth rollout on a large system) should
not be a synchronous tool call: the client timeout or a dropped connection
would lose it. `fit_surrogate(route="F", data_dir=..., output=<job dir>,
wait=False, timeout=0)` validates the request, writes `job.json`, generates
`fit_job.py` next to it and starts it detached, then returns the status
payload with `next: "job_status"`. `output` is required with `wait=False`.
The job runs with the server interpreter and writes everything under that
directory: `fit.log`, the fitter's `route_f/progress.json`, `result.json`
and the package `surrogate_package_f/`; nothing goes through a temp
directory. `job_status(job_dir)` reports the job state, the fitter progress
(`phase`, `samples_done`, `samples_total`, `substeps`) and, once finished,
`fit` plus `package_dir` - there is no import step. `cancel_training` stops a
running fit. A `running` job whose process is gone is finalized and restarted
by the next `fit_surrogate(wait=False)` on the same directory; a finished fit
is never overwritten (use a new `output`). `job.json.kind` is
`route_f_fit` (`route_d_training` for Route D), and `run_training` /
`import_fit_result` refuse a directory of the other kind.

## Route F

Route F is the open-source replacement for a vendor Krylov / balanced
truncation ROM. Its input is a first-order LTI system, not a dataset: a
`.mat` (`A/B/C[/D][/E]`), a `.npz` (dense or CSR triplets, plus optional
`input_names`, `output_names`, `sample_time`) or a Twin Builder ROM Builder
`.red` container (zip with `project_config.json` + `data.npz` / `rom0.npz`).
Without `<key>_format`, a non-square sparse matrix is inferred from
`len(indptr)` (rows+1 -> csr, cols+1 -> csc) and a square one is rejected
as ambiguous; set `A_format` explicitly for square matrices.
A directory is resolved as `.mat` -> `.npz` -> `.red`; a sibling `.red` is
attached as the vendor baseline.

1. `g0_audit(path)` returns `kind: state_space_lti`, the order, the `E`
   form, dead inputs (zero `B` columns), the slowest pole, the vendor ROMs
   with their recorded fidelity, and a ready `fit_surrogate(route="F", ...)`
   call whose order ladder is bounded by the full order.
2. `fit_surrogate(route="F", data_dir=..., params="method=both;orders=...")`
   builds a block rational Krylov basis (shift 0, sparse LU; singular shifts
   fall back to the slowest stable pole) and/or pyMOR IRKA (`irka_projection`
   `orth|biorth`; a stage basis keeps IRKA feasible on large systems), then
   validates every candidate against the full-order unit-step response
   (exact ZOH up to 1000 states; otherwise second-order BDF2 substeps, with
   the substep count sized by a truth budget - `truth_budget_seconds=` when
   given, else half of a synchronous call's `timeout`, else the 900 s job
   default; `truth_budget_rule` says which - or pinned by
   `truth_substeps=`; a budget that cannot afford one substep fails before
   the rollout starts). The grid resolves the
   fastest oscillation with at least 20 samples per period, up to 50,000
   steps, on `T_end = 6 / |slowest stable pole|`
   (shift-invert ARPACK for large sparse FOMs). The smallest candidate under the
   deployable threshold wins, where the compared error is
   `validation.effective_relative_l2 = max_rel_l2 + reference_error_estimate`;
   unstable or non-finite candidates are rejected and listed in
   `failed_candidates`.
3. Any vendor `.red` ROM is simulated on the same grid and reported under
   `metrics.official_comparison` next to its recorded fidelity, so the
   open-source ROM and the vendor ROM carry comparable numbers.
4. The result exports as `continuous_lti_state_space`: `fit_model.{json,npz}`
   + `LTI_ROM.mo`, and a package with ONNX / torch on request. The package
   uses exact ZOH, and the validation truth is exact ZOH on the full-order
   model (BDF2 substeps only above 1000 states). Fewer than 10 samples per
   fastest period is a `deployable` veto. When the truth is BDF2 substeps,
   `projection.reference_error_estimate` repeats the same rollout on the
   selected ROM against its exact ZOH as a proxy for the reference's own
   error; the estimate is added to `max_rel_l2` before the deployability
   decision, and an estimate above half the threshold is a veto ("cannot
   resolve"), so a reference too coarse to certify the threshold never
   ships as deployable. `projection.truth_substeps_rule` says whether the
   count came from the budget (`wall_clock_budget`), from `truth_substeps=`
   (`explicit_parameter`) or from the exact reference (`exact_reference`).
   When the estimate exceeds the measured `relative_l2`, or every stable
   candidate sits on one value the estimate explains (scan spread no wider
   than the estimate), the fit is reference-limited: the measured error is
   the reference's own, not the ROM's. `validation.reference_limited` and
   `reference_limited_by` (`estimate_exceeds_measured` /
   `candidates_share_the_reference_error`) say which rule fired, every
   `order_scan` row carries the flag, a warning bounds the ROM error by
   `max_rel_l2 + estimate` and prices the finer reference (`S=8 needs about
   ... s of truth budget`), and `selection_reason` names the plateau when
   the orders cannot be told apart at this substep count.
   `projection.estimate_pole_shares` decomposes the estimate by ROM pole
   (`top_poles`: real / imag / share / `h_abs_lambda`), which shows whether
   the substep count is still outside the second-order asymptotic range of
   a particular pole; `projection.spectral_reach` (max |ROM pole| over the
   FOM's Gershgorin bound) is below 1e-4 when the ROM carries none of the
   FOM's fast modes, in which case the estimate bounds the slow-mode error
   alone and a warning says so.
   `implicit_euler_deviates_from_package_by` is recorded for Modelica
   integrators that default to implicit Euler (informational, not a veto).
   `progress.json` beside the fit result tracks `load` / `basis` / `truth` /
   `rollout` / `fit_complete` / `export` / `done` and is attached to the
   fitter error when the call times out. The domain guard is
   `time_domain_only`: the
   ROM is validated for the identified unit-step response on the exported
   time range, not for arbitrary inputs.
5. Sizing `timeout` for the reference truth (measured on MotorShaft,
   186,527 states, 600 steps, laptop i9-12900H, Windows, no Docker): the
   default `timeout` of 1800 s leaves a 900 s truth budget, which at
   `t_solve` = 0.39 s buys `S=2` (`truth_seconds` 770 s,
   `reference_error_estimate` 2.1e-5) and the whole call took 1093 s; a
   pair of LU factorisations costs about 110 s here and the bracketing pole
   search about three more. `truth_substeps=4` (`timeout` 3600) took
   1365 s of truth and 1732 s wall (estimate 9.7e-6); `timeout` 5400 let
   the budget rule pick `S=10`, whose truth took 3001 s, 11% over its
   2700 s budget because the per-sample overhead is not in the sizing
   formula (still inside the timeout). To plan, budget
   `timeout >= 2 x (600 x S x t_solve + 2 x t_factor + 100 s)` with
   `truth_t_solve` / `truth_t_factor` from the `projection` block of a
   first run (S=4: 2800 s, S=8: 4400 s on this machine). A budget that
   cannot afford the requested `truth_substeps` fails in the precheck with
   the exact seconds and the `timeout` that would; the estimate is also
   added to `max_rel_l2` before the deployability decision, so a truth too
   coarse to certify the threshold is vetoed rather than shipped.
   The synchronous `timeout` also bounds the whole call, so a long rollout
   is better run as a job: `fit_surrogate(route="F", ..., output=<job dir>,
   wait=False, timeout=0, params="...;truth_budget_seconds=5400")` returns
   at once, the truth budget is no longer tied to any tool-call timeout, and
   `job_status` reports the `truth` phase from `progress.json` while it runs.

## Portable exports

Every validated fit becomes a self-contained package whose
`model/selected_model.{json,npz}` and `inference/predict.py` stay the source of
truth. `--export-formats onnx,torch` adds derived artifacts under `export/`:

| Format | Status | Validation |
|---|---|---|
| `onnx` | static, POD+RBF, DMD, scalar surface, NARX, LTI, LPV | `onnxruntime` roundtrip, float64 `rel_L2 <= 1e-8` (float32 `<= 1e-4`) |
| `torch` | static, NARX, LTI, LPV | `torch` roundtrip, float64 `rel_L2 <= 1e-8` |
| `fmu` | not exported | reported as `unsupported` with the reason |

Each entry in `metadata/manifest.json` records a SHA-256, the validation rows
and `applicability_guard: "not_embedded"`. Derived graphs never enforce the
training domain; keep using `inference/predict.py` when OOD clamping matters.
Optional backends stay out of the core dependencies:

```bash
pip install ".[export,validate]"   # onnx + onnxruntime
pip install ".[export,validate,torch]"
```

## Architecture

The server layer is intentionally small and layered:

| Module | Responsibility |
|-------|----------------|
| `cae_surrogate_advisor/cae_server.py` | twelve-tool registration, tool schemas and response shaping |
| `cae_surrogate_advisor/cae_detection.py` | bounded, exception-safe dataset and format detection |
| `cae_surrogate_advisor/cae_route_specs.py` | frozen RouteSpec single source of truth |
| `cae_surrogate_advisor/cae_planning.py` | data-driven route resolution and training plans |
| `cae_surrogate_advisor/cae_fitting.py` | `fit_surrogate` entry: validation, library probe, output ownership |
| `cae_surrogate_advisor/cae_fit_common.py` | shared fitter parameters, subprocess runner, export and metrics contract |
| `cae_surrogate_advisor/cae_arx.py` | Route C ARX in-process fit and rollout validation |
| `cae_surrogate_advisor/cae_route_c.py` | Dynamic/LTI/LPV dispatch through `run_rom_case.py` |
| `cae_surrogate_advisor/cae_route_d.py` | Route D job lifecycle: scaffold, run, status, cancel, import |
| `cae_surrogate_advisor/cae_runtime.py` | subprocess, library probe, compact and validation helpers |
| `cae_surrogate_advisor/cae_discovery.py` | configurable PhysicsNeMo skill-version lookup |
| `scripts/route_fits/` | per-route subprocess fitters (numpy/EZyRB/PyDMD/SMT) |
| `scripts/loaders/` | producer export readers and official ROM header parsing |
| `scripts/export_formats/` | ONNX and PyTorch exporters derived from the fit-result contract |

Scripts remain independent CLI tools and communicate with the MCP layer through
strict JSON result files. Package modules use relative imports and resolve their
scripts through one runtime helper. The package directory no longer shadows the
official `mcp` SDK package.

## Install

For a repository checkout:

```bash
pip install -r cae_surrogate_advisor/requirements.txt
python -m cae_surrogate_advisor.cae_server
```

For a training container that does not need the MCP server:

```bash
pip install -r cae_surrogate_advisor/requirements-core.txt
```

For a package install:

```bash
pip install .
cae-advisor-mcp
```

The package install includes the executable scripts used by the MCP server.
Setuptools never prunes `build/`: before cutting a release, delete stale
`build/`, `dist/` and `*.egg-info/` directories (or build from a clean
checkout). Otherwise modules removed or renamed in an earlier build are
packaged next to the current ones.

### Skill install

The repository root is the skill directory: clone or copy it into the
agent's skills folder (for Codex `~/.codex/skills/cae-surrogate-advisor`)
so that `SKILL.md` stays at the root next to `cae_surrogate_advisor/` and
`references/`. Register the MCP server through the `cae-advisor-mcp` entry
point after `pip install .`, which does not depend on the client's working
directory; `python -m cae_surrogate_advisor.cae_server` only works when the
checkout is on `sys.path`. When a tool rewrites `SKILL.md` or another skill
file programmatically, use Python `Path.write_text(..., encoding="utf-8")`:
a PowerShell pipeline adds a BOM or swallows trailing newlines and breaks
the YAML front matter.

## Test

```bash
python cae_surrogate_advisor/scripts/tests/run_smoke_tests.py
```

The suite can be started from any working directory: the test subprocesses
get the checkout on `PYTHONPATH`. `--only route-f,...` runs a subset and
`--workdir` chooses where fixtures and outputs go.
`--only recommend` runs the recommendation benchmark
(`references/RECOMMENDATION_BENCHMARK.md`): every detectable layout, the
official Twin Builder workshops as reference cases and the knowledge-map
selection table, with route feasibility pinned so the expected route does
not depend on what is installed on the machine.

CI runs compile, pyflakes, ruff and mypy over the whole package on Python
3.10-3.13 for Linux and Windows. A separate Ubuntu adapter job installs
TensorFlow so TFRecord coverage is not skipped, and an Ubuntu `no mcp` job
installs only the core requirements plus CPU torch, asserts the MCP SDK is
absent, and runs the full suite to cover the Route D direct-call contract.
An `installed wheel` job builds the wheel, installs it, asserts the package
resolves to site-packages, and runs the full suite from outside the checkout
with `CAE_SMOKE_TEST_INSTALLED=1`, so the packaged layout is tested the way
`pip install` delivers it. The Route D execution contract is covered by the
`smoke` matrix, `no mcp` and `installed wheel` jobs with a small torch
entrypoint; no PhysicsNeMo model template is shipped or CI-trained. A tag is
only pushed after that run is green.

## License

Apache-2.0
