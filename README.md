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

## MCP tools (6)

`env_probe`, `g0_audit`, `g1_linearity`, `convert_format`, `plan_training`,
`compute_ansys_rom`

## Architecture

The server layer is intentionally small and layered:

| Module | Responsibility |
|-------|----------------|
| `mcp/cae_server.py` | six-tool registration, tool schemas and response shaping |
| `mcp/cae_detection.py` | bounded, exception-safe dataset and format detection |
| `mcp/cae_route_specs.py` | frozen RouteSpec single source of truth |
| `mcp/cae_planning.py` | data-driven route resolution and training plans |
| `mcp/cae_runner.py` | Dynamic/LTI/LPV execution contract |
| `mcp/cae_runtime.py` | subprocess, library probe, compact and validation helpers |
| `mcp/cae_discovery.py` | configurable PhysicsNeMo skill-version lookup |

Scripts remain independent CLI tools and communicate with the MCP layer through
strict JSON result files. Package modules use relative imports and resolve their
scripts through one runtime helper; direct execution of `mcp/cae_advisor_mcp.py`
is supported by a launcher that loads the package without polluting `sys.path`.

## Install

For a repository checkout:

```bash
pip install -r mcp/requirements.txt
python mcp/cae_advisor_mcp.py
```

For a package install:

```bash
pip install .
cae-advisor-mcp
```

The package install includes the executable scripts used by the MCP server.

## Test

```bash
python scripts/tests/run_smoke_tests.py
```

CI runs compile, pyflakes, ruff and MCP type checks on Python 3.10-3.13 for
Linux and Windows. A separate Ubuntu adapter job installs TensorFlow so
TFRecord coverage is not skipped.

## License

Apache-2.0
