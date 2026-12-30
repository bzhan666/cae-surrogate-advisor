# PhysicsNeMo Official Examples Index (案例库索引)

Official problem-type -> model pairings, verified live 2026-12 from
**docs.nvidia.com/physicsnemo/latest**, and re-checked 2026-12-11 against the
local checkout (physicsnemo **2.4.0a0**). **Consult this index BEFORE empirical routing
(G3)**: an NVIDIA-validated pairing for your problem class outranks generic
architecture reasoning - it ships known-good configs, measured baselines,
and dataset adapters. Also see the PhysicsNeMo Examples Catalog:
docs.nvidia.com/physicsnemo/latest/examples_catalog.html

This index is a hint menu, not a trainer library: Route D ships no built-in
training templates. Run `physicsnemo-discover` to verify paths and classes
against the installed version, confirm one model family with the user, then
adapt that official example into the project `training_entrypoint` and run it
in the PhysicsNeMo Docker image.

## Upstream drift check (automatic since v0.28)

`references/physicsnemo_upstream.json` records the upstream state this index
was last verified against: NVIDIA/physicsnemo `main` at commit `d727d2151345`
(2026-12-23), the sha256 of every `skills/*/SKILL.md` and the
`examples/<domain>/` listings (15 domains). `python
cae_surrogate_advisor/scripts/check_physicsnemo_upstream.py` compares the
live tree with that snapshot: exit 0 no drift, 1 drift or an unusable
snapshot, 2 upstream unreachable; `--report-dir` writes a Markdown + JSON
report, `--update-snapshot` re-records the live state after a review.
`.github/workflows/physicsnemo-upstream.yml` runs it monthly and on dispatch
and goes red only when a skill or an example domain / entry changed - a
moved commit alone is informational. A red run means "review the mappings
below and the Route D architecture tables", not "the code broke"; after the
review, update the snapshot in the same commit as the mapping edits and bump
the re-checked date here.

## Version drift (G0 item) - re-checked 2026-12-11

- The local checkout is now **physicsnemo 2.4.0a0** and ALREADY CONTAINS every
  example that the v0.1 index listed as missing: `aero_graph_net`,
  `xaeronet`, `rotor37_geotransolver`, `domino_nim_finetuning`,
  `darcy_transolver`, `datacenter`, `flow_reconstruction_diffusion`,
  `navier_stokes_dpot`. Look under
  `examples/cfd/external_aerodynamics/` (aero_graph_net, xaeronet, domino,
  domino_nim_finetuning, figconvnet, unified_external_aero_recipe, aerojepa,
  active_learning_aero, moe, transformer_models) and `examples/cfd/`.
  **The old "missing from the local snapshot" note no longer applies.**
- The RUNTIME environment can still differ from the checkout: `pn-crash` was
  rebuilt on PhysicsNeMo PyPI 2.3.0 while other containers pinned 2.0.0.
  Glob the installed package before naming classes (G3 §2).
- Model classes confirmed present in 2.4.0a0: `transolver.Transolver`,
  `geotransolver.GeoTransolver`, `domino.DoMINO`,
  `meshgraphnet.{MeshGraphNet, BiStrideMeshGraphNet, HybridMeshGraphNet,
  MeshGraphKAN}`, `mesh_reduced`, `figconvnet`, plus the datapipe
  `physicsnemo.datapipes.gnn.ahmed_body_dataset.AhmedBodyDataset`.
- The official Ahmed-body RRMSE table (MGN 0.21 / BSMS-L4 0.16 / BSMS-L6 0.11)
  was re-read from the local `aero_graph_net/README.md` on 2026-12-11 and
  matches this index.
- The team's own aero_graph_net experiment lives in
  `experiments/aero_graph_net/` (conf/experiment/ahmed/{mgn,bsms_mgn}.yaml;
  MGN trained to ep500, val RRMSE 0.2268).

## Official CFD examples index (docs.nvidia.com, latest)

| Example | Model | Notes for routing |
|---|---|---|
| **AeroGraphNet - external aero (Ahmed body + DrivAerNet)** | MGN + BSMS MGN (+drag head) | **THE pairing for geometry-varying car-body aero**; official RRMSE: MGN 0.21, BSMS-L4 0.16, **BSMS-L6 0.11**; VTP in / VTP out |
| DoMINO - external aero | DoMINO (multi-scale iterative neural operator) | Geometry encoding from point clouds; DrivAerML; NIM fine-tuning variant |
| FIGConvNet - external aero | Factorized Implicit Global Convolution | Volume + surface |
| **XAeroNet-S / XAeroNet-V** | Scalable MGN (graph partitioning + halo regions) | Large-graph memory solution (S=surface, V=volume) |
| Transolver - external aero (irregular meshes) | Transolver | Attention route |
| MGN - transient vortex shedding | MGN auto-regressive | Introductory unstructured-transient example |
| **Temporal attention in Mesh-Reduced space** - vortex shedding | MGN + temporal attention + mesh reduction | Long-range coupling via reduced space (relevant to the boom-arm problem) |
| RNN - transient Navier-Stokes / Gray-Scott | RNN | Cartesian transient |
| Lagrangian MGN | MGN on Lagrangian meshes | |
| Nested FNO / Physics-guided / PINO - Darcy | FNO (+MLP trunk) | Data+physics training patterns |
| **GeoTransolver - Rotor37 compressor blades** | GeoTransolver | The official GeoTransolver recipe ("adapting this recipe to another dataset" section) - directly relevant to our box-boom attempt |
| Diffusion fluid super-resolution | Diffusion | |
| Datacenter thermal+airflow | 3D UNet | |
| Stokes flow (physics-informed fine-tuning) | MGN | Data training then physics fine-tune |
| Unified external-aero recipe (new in 2.4) | shared recipe across external-aero models | Read before writing a new external-aero datapipe |
| AeroJEPA (new in 2.4) | self-supervised aero encoder | Under `physicsnemo/experimental/models/aerojepa` - experimental, flag the training risk |
| Active learning for aero (new in 2.4) | MGN-family + acquisition loop | Budget-limited sampling of new CFD cases |

## Other domains (same docs index)

| Domain | Examples (models) |
|---|---|
| Weather | AFNO/SFNO, GraphCast, DLWP(+HEALPix), CorrDiff, StormCast, MoE, regen (generative DA), flood GNN+KAN, ModAFNO |
| Structural Mechanics | Deforming Plate (MGN); **Crash (Transolver, MGN)**; drop_test; openradioss_dataset_gen (new in 2.4 - crash data generation) |
| Healthcare | bloodflow 1D MGN; brain anomaly FNO |
| Additive Manufacturing | sintering MGN |
| Molecular Dynamics | Lennard-Jones force prediction MGN |
| Geophysics | diffusion FWI (UNet/GFN); reservoir X-MeshGraphNet |
| Generative | TopoDiff (conditional diffusion) |
| PINNs tutorials | dedicated section (user-guide/pinns-tutorials) |
| UQ / Active Learning / Guardrails / LoRA fine-tuning | dedicated user-guide sections |

## Other entry points

- PhysicsNeMo-Sym examples (PINN/BC-constrained surrogates):
  github.com/NVIDIA/physicsnemo-sym/blob/main/examples/README.md
- AhmedBodyDataset datapipe:
  `physicsnemo.datapipes.gnn.ahmed_body_dataset.AhmedBodyDataset`
  (invar: pos, velocity, reynolds_number + 6 geometry params;
  outvar: p, wallShearStress; compute_drag option)
- PhysicsNeMo-Curator (dataset prep), PhysicsNeMo-CFD, Earth2Studio
