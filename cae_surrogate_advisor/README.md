# cae-surrogate-mcp

Execution companion for the `cae-surrogate-advisor` skill. The skill makes the
engineering decision. The MCP server runs cheap, local checks and returns
structured evidence.

| Tool | Purpose | Side effects |
|---|---|---|
| `env_probe()` | Compact route/library/GPU availability; the torch GPU probe is cached per server process, restart to refresh after installing torch | none by default; GitHub read only when `check_discover=True` |
| `g0_audit(path)` | Detect and inventory supported CAE packages; report field/scalar `capabilities` and set `task_intent_required` when both are present | none |
| `g1_linearity(config, output="")` | Run fixed-mesh, geometry, scalar, Static ROM, or Response Surface gates | writes the requested basis; without `output`, writes an ephemeral basis and returns its path |
| `convert_format(source, output)` | Audit/convert CGNS, TFRecord, d3plot | writes only the requested VTU/NPZ output; the internal result JSON uses a temporary directory |
| `plan_training(..., task_intent="", g1_verdict="")` | Open-source route and implementation plan; A/B/C/E include a ready `fit_surrogate` call; Route D returns `model_recommendation` (data shape + candidate families + official example hints); `task_intent` (`scalar`/`field`/`both`) filters routes by deliverable; `g1_verdict` (`""`/`EXACT`/`NOT_LINEAR`, from `g1_linearity`) gates Route A | none |
| `scaffold_training(data_dir, output, architecture=..., training_entrypoint=...)` | Write a self-contained Route D job directory (config, generated runner, requirements); the model family is a confirmed label and the entrypoint is mandatory (no built-in trainer) | writes the job directory; never starts training |
| `run_training(job_dir, ...)` | Start a scaffolded Route D job as a detached subprocess | starts `train.py`; writes `job.json` and `train.log` |
| `job_status(job_dir, ...)` | Report job state, process liveness and a log tail; for a Route F fit job also the fitter `progress`, the fit result and, once finished, `package_dir` | finalizes a stale job |
| `cancel_training(job_dir, ...)` | Stop a running Route D training job or Route F fit job and mark it cancelled | finalizes an already-exited job; writes `job.json` |
| `import_fit_result(job_dir, output, ...)` | Package a finished checkpoint as a `neural_operator` package | writes the package directory; runs the importer in a subprocess |
| `fit_surrogate(route, data_dir, ...)` | Fit routes A/B/C/E/F and export a portable package; `wait=False` runs a Route F fit as a detached job | writes the fit and package directories; ephemeral when `output=""`; a job needs an explicit `output` |
| `export_surrogate(result, output, ...)` | Package an existing fit-result pair; optional ONNX/PyTorch graphs | writes the requested package directory |

Fit results report one of three `status` values: `ok` (validated and
exported), `not_deployable` (the fit completed but validation failed;
`export_skipped_reason` names the failed gate), or `error` (the fitter did
not produce a usable result). Check `status`, not just the presence of a
result directory, before consuming a fit.

The MCP server never starts a process implicitly: a Route D training job
begins only when the caller explicitly invokes `run_training`, and a Route F
fit job only with `fit_surrogate(wait=False)`; planning, scaffolding and
synchronous fits never leave a process behind. It never launches commercial
solvers, and its scope ends at a trained surrogate model package.
It supports both MCP SDK 1.x (`FastMCP`) and 2.x (`MCPServer`).
Invalid input uses the MCP `ToolError` channel, while an analysis subprocess
that completed nonzero returns structured evidence with `returncode` and an
error tail.

## Token policy

Every tool defaults to compact structured output. Use
`response_format="report"` only for failure diagnosis or when the user asks for
raw evidence. `g1_linearity` also caps raw diagnostics to a short head/tail;
`g0_audit` omits the raw report in compact mode.
Subprocess tools write strict JSON result files with `--json-out`; MCP reads
those files and does not scrape verdict text or parse JSON from stdout.

## Supported audit paths

- OpenFOAM case directories
- VTU, VTP and VTK mesh files
- CGNS, TFRecord and LS-DYNA d3plot through `cae_surrogate_advisor/scripts/format_adapters.py`
- Ansys Twin Builder packages through
  `cae_surrogate_advisor/scripts/loaders/twin_builder_exports.py`,
  `scripts/g0_audit.py` and `scripts/g1_linearity.py`
  (`package_type: "static_rom"` / `"response_surface"`); the exports are
  fixtures and comparison baselines only
- Simcenter scalar `.data` tables and CSV/TSV time series
- MeshGraphNet-style TFRecord datasets (`meta.json` + `.tfrecord` shards) ->
  `recommended_route: "D"`; a shard without `meta.json` is only a format
  conversion and the audit says so
- Fixed-mesh and geometry-varying sample packages

## Local execution entries

- `cae_surrogate_advisor/cae_fitting.py` exposes `fit_surrogate` for routes
  A/B/C/E/F. Each fitter runs as a subprocess (the MCP process never imports
  EZyRB, PyDMD, SMT or pyMOR), then `export_surrogate_package.py` runs
  immediately. Datasets follow one layout: `train/inputs.csv + outputs.csv
  (+time.csv)` or `samples.npz`, optional `validation/`, plus `inputs.json`,
  `outputs.json` and `ports.json`. Output ownership: with `output` given,
  every artefact (`route_<method>/`, `surrogate_package_<method>/`) stays
  under that directory; without `output`, the server uses a `cae_fit_*` temp
  directory, marks the result `ephemeral: true` with `cleanup: "caller"` and
  keeps a successful fit for the caller to pick up, removing only failed
  runs itself (`cleanup: "server"` on failure). Route C Dynamic/LTI/LPV go
  through `run_rom_case.py`;
  `compute_ansys_rom` was the former alias and has been removed.
  `fit_surrogate(route="F", wait=False, output=<job dir>)` records the
  validated request in `<job dir>/job.json`, generates `fit_job.py` and
  starts it detached (`cae_fit_jobs.py`); `job_status` reads `result.json`
  and the fitter's `progress.json`, `cancel_training` stops it. Route F's
  truth budget is `truth_budget_seconds=`, else half of a synchronous
  `timeout`, else 900 s for a job (`truth_budget_rule`).
- `cae_surrogate_advisor/cae_route_d.py` exposes the Route D lifecycle:
  `scaffold_training` writes `config.json`, a generated `train.py`,
  `requirements.txt` and `job.json` and requires a project
  `training_entrypoint` (no built-in trainer ships; `architecture` is the
  confirmed model-family label); `run_training` starts the detached training
  subprocess (Docker is the official path, `runner="native"` is an explicit
  development fallback); `job_status` reports liveness plus a log tail;
  `import_fit_result` runs `scripts/import_neural_operator.py` to package
  `checkpoint.pt` + `architecture.json` into a `neural_operator` package with
  a torch-only inference runtime. The MCP process never imports torch. The
  process layer (`job.json`, detach rules, pid identity, status payload,
  cancellation) lives in `cae_jobs.py` and is shared with Route F fit jobs
  (`job.json.kind`: `route_d_training` / `route_f_fit`).
- `cae_surrogate_advisor/scripts/run_rom_case.py` auto-detects Dynamic/LTI/LPV packages, infers
  Dynamic splits from official `learnCases`, performs training-only Dynamic
  model-zoo selection, fits a compact open-source model, writes `.run.json` +
  result JSON, and compares vendor metrics when present.
- `cae_surrogate_advisor/scripts/export_surrogate_package.py` converts validated results to a portable
  `model/`, `inference/`, `metadata/`, `validation/`, and `reports/` package.
  LTI also exports a state-space Modelica block; LPV prefers stable causal
  convolution for portable inference. `--export-formats onnx,torch` adds derived
  graphs under `export/`; each one is validated against `inference/predict.py`
  before it may report `status: "ok"`.

Optional export backends:

```bash
pip install ".[export,validate]"   # onnx + onnxruntime
pip install ".[export,validate,torch]"
```

Optional format readers:

```bash
pip install tensorflow       # TFRecord
pip install lasso-python     # d3plot
```

## Install

Use the interpreter that will host the MCP server:

```bash
pip install -r cae_surrogate_advisor/requirements.txt
python -m cae_surrogate_advisor.cae_server
```

For normal client registration, install the package so the console entry point
is independent of the directory used to start the client:

```bash
pip install .
cae-advisor-mcp
```

The server finds executable scripts inside its own
`cae_surrogate_advisor/scripts/` package.

The importable implementation is `cae_surrogate_advisor.cae_server`. Internally,
tool registration is separated from detection, route planning, runtime execution
and PhysicsNeMo discovery. Package modules use relative imports, and
`cae_runtime.py` is the single subprocess and scripts-location entry point.
Scripts support direct file execution for CAE workflows and package imports for
embedded use; their shared imports select the matching form automatically.

## Register with Codex

After `pip install .`, use the console entry point in the active Codex
configuration:

```toml
[mcp_servers.cae-surrogate-advisor]
command = "cae-advisor-mcp"
```

Point `command` at an interpreter that has `mcp` and the optional analysis
dependencies installed. Restart Codex after changing the configuration.

## Claude Code and OpenCode

Claude Code:

```bash
claude mcp add cae-surrogate-advisor -- cae-advisor-mcp
```

OpenCode:

```json
{
  "mcp": {
    "cae-surrogate-advisor": {
      "type": "local",
      "command": ["cae-advisor-mcp"],
      "enabled": true
    }
  }
}
```

## One-stop flow

1. `env_probe()` returns feasible routes and exact `pip install` commands.
2. `g0_audit(path)` identifies the dataset, checks format/layout and reports
   `capabilities` (field surfaces vs scalar QOI). When both are present it
   sets `task_intent_required: true`: ask the user which deliverable is
   needed (`field`, `scalar` or `both`) instead of assuming one.
3. `g1_linearity(config)` returns the gate verdict and numeric evidence.
4. G2/G3 choose the route and architecture from that evidence and the
   confirmed task intent. Pass the verdict as `plan_training(g1_verdict=...)`:
   Route A is a candidate only for `EXACT`; with `NOT_LINEAR` the candidates
   drop A and the gap says why. The expected route per layout is
   `references/RECOMMENDATION_BENCHMARK.md`.
5. `plan_training(..., task_intent=..., g1_verdict=...)` returns the open-source primary
   stack, runtime,
   alternatives, implementation recipe and missing install commands. Routes
   A/B/C/E return `commands.mcp`, a ready `fit_surrogate` call, with
   `executable: true` and `reference_tutorials`. Without `task_intent` the
   plan assumes `scalar` and flags `intent_assumed: true`; a route that
   cannot serve the intent is reported in `gaps`. Route D returns
   `model_recommendation` (data shape, candidate model families, official
   PhysicsNeMo example hints, `builtin_templates: []`) and `commands.mcp`
   for `scaffold_training`. `executable` is true only after a real
   `training_entrypoint` is supplied; until then `gaps` requires
   `physicsnemo-discover`, user confirmation of one model family, and an
   adapted entrypoint. `commands.docker_argv` / `commands.native_argv` are
   argument lists, never shell strings. `route_feasibility["D"]` reports
   `feasible_native` and `feasible_via_docker`; Docker is the official path,
   so `execution_mode` is `docker` only when the daemon answers and the image
   is local, and `run_training(runner="auto")` never pulls or silently runs
   natively (`runner="docker"` may pull; `runner="native"` is an explicit
   development fallback). Route F is executable through `fit_surrogate`.

If MCP is not connected, the skill falls back to the same scripts and keeps
working.
