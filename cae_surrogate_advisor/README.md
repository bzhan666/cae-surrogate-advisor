# cae-surrogate-mcp

Execution companion for the `cae-surrogate-advisor` skill. The skill makes the
engineering decision. The MCP server runs cheap, local checks and returns
structured evidence.

| Tool | Purpose | Side effects |
|---|---|---|
| `env_probe()` | Compact route/library/GPU availability | none by default; GitHub read only when `check_discover=True` |
| `g0_audit(path)` | Detect and inventory supported CAE packages | none |
| `g1_linearity(config, output="")` | Run fixed-mesh, geometry, scalar, Static ROM, or Response Surface gates | writes the requested basis; without `output`, writes an ephemeral basis and returns its path |
| `convert_format(source, output)` | Audit/convert CGNS, TFRecord, d3plot | writes only the requested VTU/NPZ output; the internal result JSON uses a temporary directory |
| `plan_training(...)` | Open-source route and implementation plan | none |
| `compute_ansys_rom(...)` | Auto-detect and compute a Dynamic/LTI/LPV local baseline | writes JSON and optional portable model package |

The MCP server never starts training, GPU jobs or commercial solvers. Its scope
ends at a trained surrogate model package.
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
- Ansys Twin Builder packages through `cae_surrogate_advisor/scripts/ansys_g0_audit.py`
  and `cae_surrogate_advisor/scripts/ansys_g1.py`
  (`package_type: "ansys_static_rom"` / `"ansys_response_surface"`)
- Simcenter scalar `.data` tables and CSV/TSV time series
- Fixed-mesh and geometry-varying sample packages

## Local execution entries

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
2. `g0_audit(path)` identifies the dataset and checks format/layout.
3. `g1_linearity(config)` returns the gate verdict and numeric evidence.
4. G2/G3 choose the route and architecture from that evidence.
5. `plan_training(...)` returns the open-source primary stack, runtime,
   alternatives, implementation recipe and missing install commands.
   `training_entrypoint="..."` adds commands only when a real entrypoint is
   supplied and exists. Commands are returned as argument lists in
   `commands.docker_argv` and `commands.native_argv` (never shell strings).
   Without a valid entrypoint, `commands` is `{}` and the missing prerequisite
   is reported in `gaps`.

If MCP is not connected, the skill falls back to the same scripts and keeps
working.
