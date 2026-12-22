# G3 - Neural Architecture Selection (Route D)

Reach this gate only if G1/G2 routed you to neural operators. Three
disciplines apply, in order:

## 1. Official examples index FIRST (read `references/PHYSICSNEMO_EXAMPLES.md`)

If the physics domain has an NVIDIA-validated example pairing, that pairing
outranks generic architecture reasoning - it comes with known-good configs,
measured baselines, and dataset adapters. Example: geometry-varying external
aero on Ahmed body -> AeroGraphNet (MGN + BSMS MGN), official validation
RRMSE MGN 0.21 / BSMS-L6 0.11. Only when no official pairing exists (or it
does not fit the task shape) fall through to empirical routing below.

**Preferred delegation**: if the `physicsnemo-discover` skill is available in
the environment, hand model / example / datapipe discovery to it first -
it live-verifies paths and class names against the user's installed version.
Do not duplicate its work and do not recommend a model from static references
alone. If it is NOT installed, proceed with the static index above plus the
live-grounded discipline below, and flag the result as "unverified - no
discovery skill available".

## 2. Live-grounded discovery (do not cite from memory)

1. Locate the user's framework installation (e.g. PhysicsNeMo package dir).
2. Glob `physicsnemo/models/*/` and read each candidate family's
   `__init__.py` to confirm exported classes and current names.
3. Check the examples directory for the domain (structural / cfd / ...).
4. Flag anything under `experimental/` as "API may change, training risk".
5. Datapipes are independent of models - enumerate separately
   (`physicsnemo/datapipes/*`).

## 3. Empirical routing rules (measured on a structural static case)

Case: fixed 192k/58k-node meshes, parametric interface loads -> U/S fields.
Four architectures trained identically (per-case physical relative-error loss,
hard BC enforcement):

| What the field is | Winner | Evidence | Loser & why |
|---|---|---|---|
| Local-gradient quantity (stress, strain, hotspots at holes) | **GNN local message passing (MGN)** | S relL2 0.159, peak -7% | Transolver 0.846: physics-slice compression is a low-rank bottleneck that washes out localized high-gradient detail |
| Global-integral quantity (displacement of a long arm) | **Global attention (Transolver)** | U struct 0.524 vs MGN 0.622 | MGN needs tens of message-passing hops to carry load info across the domain; attention does it in 1-2 layers |
| Both at once | multiscale GNN (BiStride/BSMS: U-Net coarsen-refine on top of MGN) or dual-head deployment | untested in this case | single-architecture attempts traded one field for the other (v2: U better, S worse) |

Routing summary:
- **Stress/strength screening** -> MGN first (local machinery).
- **Displacement assessment** -> Transolver/global attention first.
- **Need both in one model** -> try multiscale GNN (BSMS-MGN, Hybrid-MGN with
  world edges) before attention-only models; keep dual-head (separate
  displacement and stress models) as the zero-risk fallback.

## 4. Architecture menu by data shape (PhysicsNeMo ecosystem)

| Data shape | Candidate families (verify live) |
|---|---|
| Regular Cartesian grid | FNO variants, UNet/AUNet, AFNO, DPOT |
| Unstructured fixed mesh, transient | MeshGraphNet, BiStrideMeshGraphNet (multiscale), HybridMeshGraphNet, Mesh_Reduced |
| Unstructured mesh, attention-based | Transolver, GeoTransolver (experimental - see risks) |
| Varying geometry point clouds | DoMINO, figconvnet family |
| Parametric operator (function in -> field out) | DeepONet, FNO |
| Scalar/vector responses | plain MLP / kriging (not PhysicsNeMo's job) |

## 5. Experimental-architecture stability checklist

An experimental model (e.g. GeoTransolver) failed to train TWICE on the case
study: loss explosions to ~60 in early epochs, stress head frozen at
relL2 ~ 1.0 for 200+ epochs (collapsed to predicting near-zero field).
Required checklist before endorsing or debugging such runs:

1. Gradient clipping (norm ~1.0) from step 1.
2. Loss warmup: stable normalized MSE for the first N epochs, then switch to
   the target loss.
3. Lower initial LR; verify LR continuity when resuming (CosineAnnealingLR is
   recursive - resuming a finished schedule pins LR at eta_min unless you
   explicitly jump to the closed-form value at the resume position).
4. Watch for a frozen output head: if one field group's relL2 stays pinned
   at ~1.0 across validations, the head has collapsed - do not just train
   longer.
5. Loss spikes of 10-60x in early epochs are a stop signal: fix before
   burning GPU-days.
6. Track per-field-group metrics separately (see G4); a single combined
   score hides a collapsed head.

## 6. Route D delivery contract

Route D is executed as an explicit asynchronous job, never started by the
advisor on its own. Model and example discovery still prefers the
`physicsnemo-discover` skill; this section only fixes what a finished job
must deliver.

1. `scaffold_training(data_dir, output, architecture=...)` writes
   `config.json`, a generated `train.py`, `requirements.txt` and `job.json`.
   `architecture="geotransolver_crash"` and `"mgn"` copy a built-in executable
   template into the job; every other value selects guidance text only, and
   `custom` requires a `training_entrypoint`. With `params="time_index=all"`
   the scaffold refuses VTP sample folders whose samples do not share the
   same time steps and point count.
2. The entrypoint implements `run(config)` or `main(config)` and writes into
   the job directory:
   - `checkpoint.pt`: torch `state_dict`
   - `architecture.json`: `architecture`, `builder: "module:factory"` (or a
     `builder_file` copied into the package as `builder.py`), `input_schema`,
     `output_schema`, optional `input_ranges`, `example_input` and
     `builder_kwargs`
   - `metrics.json`: an object; `"deployable": false` marks the model
     non-deployable
3. `run_training(job_dir, runner="auto")` starts `train.py` as a detached
   subprocess, natively or inside the PhysicsNeMo Docker image when the native
   stack is missing and the image is already pulled (`auto` never pulls;
   `runner="docker"` does);
   `job_status(job_dir)` polls liveness and a log tail; the generated runner
   writes `result.json` with `completed`, `not_deployable` or `error`.
4. `import_fit_result(job_dir, output)` packages the checkpoint as a
   `neural_operator` package: `model/checkpoint.pt`,
   `model/architecture.json`, `model/selected_model.json`, and
   `inference/load_model.py` + `inference/predict.py`, which depend only on
   torch and numpy and carry the same `applicability` / `ood_policy` guard
   as every other package.

The MCP process never imports torch; training and import run in subprocesses.
Real MGN/DoMINO training needs the PhysicsNeMo environment and its official
examples; a torch stub only verifies the execution chain, not model accuracy.
The built-in `mgn` template is executable but its accuracy on a real dataset
has not been validated yet - treat its `metrics.json` as the evidence, not
the template.
