# v0.10 Scope Reset

## Boundary

`cae-surrogate-advisor` is an open-source surrogate model builder. Its scope is:

1. data feasibility and algorithm routing;
2. local deterministic open-source fitting;
3. validation and vendor comparison evidence;
4. a loadable surrogate model package with inference and metadata.

It intentionally excludes live data ingestion, state estimation, online
calibration, drift monitoring and a full digital twin runtime.

## Added

- Standard surrogate package exporter for Static/Response Surface, Dynamic NARX,
  LTI/TDVF and LPV.
- Portable `predict.py` for affine field basis, polynomial NARX, continuous LTI
  state-space and causal LPV convolution.
- Model manifest, input/output metadata, training configuration, validation
  metrics/scenarios, model card and validation report.
- Existing `run_rom_case.py --export-dir` and MCP `compute_ansys_rom(..., export=True)`
  now produce the standard package without adding an MCP tool.

## Defaults

- LPV portable inference prefers stable causal convolution. The diagnostic local
  state-space implementation remains available for analysis but is not promoted
  as the default deployable model.
- MCP tool count remains six; token-efficient compact output remains the default.
