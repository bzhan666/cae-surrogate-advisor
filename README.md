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
datasets; model discovery delegates to the `physicsnemo-discover` skill for
live repo verification.

## MCP tools (6)

`env_probe`, `g0_audit`, `g1_linearity`, `convert_format`, `plan_training`,
`compute_ansys_rom`

## Install

```bash
pip install -r mcp/requirements.txt
python mcp/cae_advisor_mcp.py
```

## Test

```bash
python scripts/tests/run_smoke_tests.py
```

## License

Apache-2.0
