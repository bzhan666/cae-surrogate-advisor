# v0.15 Export Formats Plan

## Target

`v0.15.0` adds standard interchange exports to portable surrogate packages while
keeping `model/selected_model.{json,npz}` and `inference/predict.py` as the
source of truth and reference implementation.

The implementation must not expand the skill into training Route B/C/D/E/F.
It only accepts finished, array-based fit results and derives standard exports.

## Required outcomes

1. Add an array-only fit-result contract:
   - `selected_model.json`
   - selected-model NPZ with named arrays
   - explicit `model_type`
   - no pickle and no imports of EZyRB, PyDMD, SMT or PhysicsNeMo.
2. Put derived exporters under `cae_surrogate_advisor/scripts/export_formats/`.
3. Export ONNX by default for supported deterministic types.
4. Add optional FMU 2.0 and PyTorch exports without making OpenModelica, FMPy,
   ONNX Runtime or PyTorch core dependencies.
5. Record every derived artifact in `metadata/manifest.json` with:
   - SHA-256
   - format parameters
   - validation status
   - explicit reason for `unverified`, `skipped` or `unsupported`
   - `applicability_guard: "not_embedded"`.
6. Preserve OOD handling in `predict.py` and metadata; do not claim that ONNX,
   FMU or PyTorch enforce applicability.
7. Add MCP access for exporting external fit-result contracts without routing
   them through `compute_ansys_rom`.

## Supported delivery matrix

| model_type | ONNX | FMU 2.0 | PyTorch |
|---|---|---|---|
| `affine_field_basis` | required | CS plus optional ME | optional |
| `polynomial_narx` | required loop graph | CS discrete block | optional |
| `continuous_lti_state_space` | required loop graph | CS plus optional ME | optional |
| `causal_lpv_convolution` | required loop graph, linear parameter interpolation | deferred unless verified | optional |
| Route B / C / E array contracts | contract-driven | contract-driven | only when a declared schema needs it |
| `neural_operator` | via `torch.onnx.export` | no | required source format |
| Route F | unsupported with explicit reason | unsupported with explicit reason | unsupported with explicit reason |

## Validation rules

- Validate every exported format against `predict.py`.
- Use at least three requests: training-domain, boundary and out-of-domain.
- Record `max_abs_diff` and `rel_L2`.
- Float64 ONNX target: `rel_L2 <= 1e-8`.
- Float32 ONNX target: `rel_L2 <= 1e-4`.
- FMU target: `rel_L2 <= 1e-6`.
- A format must not report `status: "ok"` without validation evidence.
- Missing validation tools produce `unverified`; missing optional compilers
  produce `skipped`; unsupported model types produce `unsupported` with reason.

## Delivered in v0.15.0

All four phase-1 blockers are closed and the release ships:

- `export_formats/contract.py`: the array-only fit-result loader and writer.
- `export_formats/onnx_export.py`: static, NARX, LTI and LPV graphs, validated
  in float32 and float64 with `Scan` for every dynamic type.
- `export_formats/torch_export.py` plus `torch_model.py`: a self-contained
  `predict.py` copy, `model.pt` and `config.json` per package.
- `run_rom_case.py --export-formats`, the `export_surrogate` MCP tool and a
  manifest `exports` block with SHA-256 and per-request validation rows.

PyTorch replaces FMU in this release. No OpenModelica installation or C
compiler is available in the reference environment, so FMU stays reported as
`unsupported` with an explicit reason instead of an unverified artifact.
Both derived formats assume zero initial state for NARX and require the request
time step to match the exported `sample_period` for LTI and LPV.

## Preserved phase-1 WIP

The first incomplete implementation is preserved locally on:

    wip/v0.15-phase1-onnx  (commit f50f411)

It contains:

- the initial fit-result contract loader and writer,
- initial ONNX builders for static, dynamic, LTI and LPV models,
- exporter orchestration and manifest `exports` metadata,
- a regression check for dynamic ONNX roundtrip.

It is not releaseable.

## Known phase-1 blockers

1. Static ONNX generation passes the checker, but roundtrip values do not yet
   match `predict.py`; inspect the feature construction, especially affine bias
   and active-input standardization.
2. Dynamic and LTI ONNX runtime validation rejects the loop subgraph input
   arity. Build a minimal hand-written ONNX loop fixture before integrating it
   into the exporter.
3. LPV has no passing ONNX roundtrip. Its linear parameter approximation must
   be tested separately from the causal convolution graph.
4. FMU and PyTorch exporters were not started.

## Restart order

1. Resume on `wip/v0.15-phase1-onnx`.
2. Fix and lock static `affine_field_basis` ONNX roundtrip first.
3. Add float64 and float32 tests plus deterministic SHA-256 checks.
4. Build standalone dynamic and LTI ONNX loop fixtures, then integrate.
5. Add LPV linear-interpolation validation separately.
6. Add FMU and PyTorch in isolated commits.
7. Add CLI/MCP access and documentation only after the formats pass validation.
8. Tag `v0.15.0` once all accepted tests pass; do not reuse or move the tag.
