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

| Route | Method | Primary library |
|-------|--------|----------------|
| A | Exact affine/linear basis | numpy lstsq |
| B | POD + surrogate (RBF/Kriging/MLP) | EZyRB |
| C | Dynamic ROM / ARX / DMD | PyDMD |
| D | Neural operator (MGN/BSMS/Transolver) | PhysicsNeMo |
| E | Scalar response surface | SMT |
| F | Projection ROM | pyMOR |

Route selection is data-driven, not priority-ordered. Route D is a valid
primary recommendation for geometry-varying / high-rank / strongly nonlinear
datasets; model discovery prefers the `physicsnemo-discover` skill and uses an
explicitly unverified fallback when that skill is unavailable.

## MCP tools (7)

`env_probe`, `g0_audit`, `g1_linearity`, `convert_format`, `plan_training`,
`compute_ansys_rom`, `export_surrogate`

## Portable exports

Every validated fit becomes a self-contained package whose
`model/selected_model.{json,npz}` and `inference/predict.py` stay the source of
truth. `--export-formats onnx,torch` adds derived artifacts under `export/`:

| Format | Status | Validation |
|---|---|---|
| `onnx` | static, NARX, LTI, LPV | `onnxruntime` roundtrip, float64 `rel_L2 <= 1e-8` (float32 `<= 1e-4`) |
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
| `cae_surrogate_advisor/cae_server.py` | six-tool registration, tool schemas and response shaping |
| `cae_surrogate_advisor/cae_detection.py` | bounded, exception-safe dataset and format detection |
| `cae_surrogate_advisor/cae_route_specs.py` | frozen RouteSpec single source of truth |
| `cae_surrogate_advisor/cae_planning.py` | data-driven route resolution and training plans |
| `cae_surrogate_advisor/cae_runner.py` | Dynamic/LTI/LPV execution contract |
| `cae_surrogate_advisor/cae_runtime.py` | subprocess, library probe, compact and validation helpers |
| `cae_surrogate_advisor/cae_discovery.py` | configurable PhysicsNeMo skill-version lookup |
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

For a package install:

```bash
pip install .
cae-advisor-mcp
```

The package install includes the executable scripts used by the MCP server.

## Test

```bash
python cae_surrogate_advisor/scripts/tests/run_smoke_tests.py
```

CI runs compile, pyflakes, ruff and MCP type checks on Python 3.10-3.13 for
Linux and Windows. A separate Ubuntu adapter job installs TensorFlow so
TFRecord coverage is not skipped.

## License

Apache-2.0
