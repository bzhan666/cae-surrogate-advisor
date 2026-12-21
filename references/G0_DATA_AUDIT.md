# G0 - Data Audit

Goal: a complete, trap-aware inventory of the dataset BEFORE any modeling.
Produce a table the user can verify. Do not proceed to G1 until the table is
complete.

## 1. Inventory checklist

`scripts/linearity_check.py --audit` (fixed mesh) and
`scripts/geometry_varying_linearity_check.py --audit` (per-case meshes, reads
every case) print most of this table - splits, mesh size, field layout, mask
coverage, per-input extremes per split, numeric rank - without fitting.
`scripts/g0_audit.py --dir <package>` additionally auto-detects Ansys
Twin Builder packages (Static ROM, Dynamic ROM, LPV, Thermal Model
Identification, Response Surface) and prints the same G0 facts.
`scripts/state_space_audit.py --dir <dir>` inventories first-order
state-space inputs (`.mat` v5/v7, `.npz`, ROM Builder `.red`): order,
matrix shapes, sparsity, `E` form, sample time, pole range, dead inputs and
the vendor ROM fidelity table.

| Item | What to record | Common traps |
|---|---|---|
| Mesh type & size | structured / unstructured / point cloud; nodes, elements, element types (linear vs quadratic, e.g. C3D10 = 10-node tetra) | Quadratic elements: mid-edge nodes are real DOFs; never drop them |
| Field arrays | names, shapes, dtype, units | Legacy suffix traps: `_mm`, `_MPa`, `rho_tonne_mm3` must be converted per their names |
| Node/element IDs | native solver IDs (e.g. CCX) vs VTK/zero-based indices | "same number" ≠ "same index"; surface↔volume maps may be ID-lookup, not slicing |
| Field layout | node-major `[N, per_node]` (e.g. per node: U3 + S6) vs separate arrays | Taking the first 3N entries of an interleaved `[N*9]` array as "U" silently mixes in stress |
| Masks | evaluation region masks (e.g. `structural_eval_mask`, `far_field_mask`), fixed/Dirichlet masks | Masks exclude connection neighborhoods - report global AND masked metrics separately |
| Splits | producer's manifest (train/val/test sizes and IDs) | NEVER re-split randomly; parent/child case groups must stay in one split |
| Inputs | parameter names, dimension, per-component extremes per split | Extremes ≠ rectangular domain; rank-check the input matrix; note degenerate columns (all-zero directions) |
| Constant effects | gravity, ambient state, fixed pose | Constant => affine model needs an INTERCEPT term (baseline field) |
| Coordinate frames | local vs world, rotation matrices | Forces: `F_local = R.T @ F_world`; display transforms differ for vectors vs tensors |
| State-space inputs | `A`/`B`/`C`[/`D`][/`E`] matrices (`.mat` v5/v7, `.npz`, ROM Builder `.red`): order, shapes, sparsity, `E` form, sample time, pole range, zero `B` columns | `.red` is a ROM Builder zip container (its vendor ROMs are baselines, not pyMOR state); MAT v7.3 is HDF5 and unreadable by `scipy.io.loadmat`; a zero `B` column is a dead input, not a modelling failure |

## 2. Concrete trap catalog (from real projects)

1. **Unit suffixes**: fields named `disp_mm`, `stress_MPa` - convert, then
   treat as SI. Mixed-unit datasets break least-squares fits silently.
2. **Interleaved layout**: label vector `[N*9]` where each node contributes
   `[Ux,Uy,Uz,Sxx,...,Szx]`. Slicing `[:3N]` for "U" is WRONG; reshape to
   `[N,9]` first, then slice columns.
3. **ID mapping**: `surface_ccx_node_ids` matched into `volume_ccx_node_ids`
   by ID lookup (searchsorted), not by row order.
4. **Rotation frames**: loads delivered in world frame must be rotated into
   the part-local frame before entering the surrogate input vector.
5. **Rank deficiency**: planar load sets (e.g. all Fx = 0) give input-matrix
   rank < parameter count. Report the numeric rank; degenerate directions
   cannot be learned by any model.
6. **Hidden constants**: gravity or ambient conditions present in every run
   => the map is affine, not linear; an intercept/baseline field is required.
7. **Result provenance**: nodal S/E are integration-point extrapolations,
   not raw IP data; von Mises must be recomputed from the tensor, never
   summed across load cases.
8. **No parameter variation**: a single case, or inputs that are identical in
   every run, leaves the parametric map undefined. The verdict is **N/A**,
   not "linear" - redirect to more conditions or to a single-trajectory route
   (DMD / modal analysis). Both scripts detect this and refuse to fit.
9. **Collinear inputs**: numeric rank < parameter count means some directions
   are unidentifiable by any model. The scripts print the rank; report it
   instead of promising coverage that the data cannot support.
10. **2D fields exported as colormapped images** (PNG/JPG, e.g. STAR-CCM+
    Design Manager exports): the file stores 8-bit RGB after colormap
    mapping, not scalar values. Invert the colormap (or request the raw
    field export), read the colorbar bounds from the export JSON, and only
    then compute physical relL2. RGB differences are quantization noise: on
    the Siemens WakeFraction demo an RGB-POD stayed at ~52% validation error
    with 7 modes, while the official POD reported 95.31% fidelity on the
    same data.
11. **Scalar QOI tables** (`.data` XY tables, CSV/TSV of Cd/Cl/efficiency
    maps): not mesh fields - no node/mask layout, and the split is usually
    two files (T/V) or a column. Use `scripts/scalar_linearity_check.py`;
    report duplicates, numeric rank, and whether validation rows fall inside
    the train input box.
12. **Ansys Twin Builder packages** have five distinct layouts that the
    generic readers miss: Static ROM (`Snapshots/*.bin` = 8-byte count header
    + float64, `doe.csv`, `settings.json`), Dynamic ROM (`<scenario>/*_exc.csv`
    and `*_out.csv`, `;`-separated), LPV (`dataInfo.txt` + training files
    with `//` header lines), Thermal Model Identification
    (`Input_PortNames.txt` + `*.out` step responses) and Response Surface
    (`inputs.dat` + `outputs.dat`). Use `scripts/g0_audit.py`.
    When a container has no reader, stop at G0 and ask for an export
    (CSV/VTU); never guess-parse a binary container.
13. **Dynamic coverage is trajectory-level, not box-level.** In the Siemens
    CFD dynamic ROM case all four scenarios had the same input min/max
    (300-1000 K, 3-5 m/s) but different time histories; a single-scenario
    ROM failed on the other scenarios. Report input time profiles, not only
    extremes, when the task is dynamic.
14. **Zero / near-zero outputs** (e.g. a design point with zero load, a
    snapshot with near-zero displacement): relative error is undefined or
    dominated by round-off. Report absolute error for those rows/snapshots
    and exclude them from the relative-error statistic. Real cases:
    Twin Builder FEM-nonlinear snapshot 1 (6.6e-7 m absolute) and Response
    Surface design point (0,0) -> (0,0,0).
15. **Common binary formats have standalone adapters**: CGNS (pyvista/VTK,
    can export VTU and then feed `linearity_check.py`), tfrecord (DeepMind
    MeshGraphNet schema via tensorflow, can export NPZ), d3plot (LS-DYNA via
    optional `lasso-python`). Use `scripts/format_adapters.py`; CGNS/tfrecord/
    d3plot are no longer "unreadable" by the skill once the adapter's
    dependencies are present.
16. **CGNS byte-order trap**: CGNS files may be saved in big-endian or
    little-endian. VTK's CGNS reader defaults to little-endian and does NOT
    auto-detect byte order. Symptom: field values are garbage (e.g. -1.2e+219,
    -1.4e+297) while the structure (points/cells/arrays) is correctly read.
    Fix: use h5py to read the HDF5 backing store directly, or ask the data
    provider for a VTU/CSV export.
17. **d3plot version trap**: LS-DYNA d3plot has multiple version variants
    (940/970/971/980/R etc.); lasso-python does NOT cover all variants.
    Symptom: `RuntimeError: Unknown file type '...'` from lasso. This is a
    format ecosystem fragmentation issue, not a skill bug. Workaround: use
    LS-DYNA's own d3plot converter, FEMZIP, or ask the CAE engineer for
    VTP/VTU export. The `format_adapters.py` d3plot reader will stop here
    (G0) and the advisor will suggest export alternatives.
18. **State-space containers are not all pyMOR state.** An Ansys Twin
    Builder ROM Builder `.red` file is a zip (`project_config.json`,
    `project_data.json`, an npz payload with the full-order matrices, and
    `project_model.json` listing vendor ROMs with a nominal fidelity
    table). Read the matrices for the full-order model and keep the vendor
    ROMs as advisory baselines (`official_comparison`); never load a `.red`
    into pyMOR directly. Two more traps in the same family: MAT v7.3 files
    are HDF5 (`scipy.io.loadmat` raises `NotImplementedError`) - export
    `A/B/C[/D][/E]` as `.npz` or re-save as MAT v5/v7; and a zero column of
    `B` is a dead input that no projection can carry - report it
    (`dead_inputs`) and exclude it from the validation metric instead of
    diluting the error with a zero-on-zero channel.

## 3. Report format (G0 output)

```
Dataset: <path>
Mesh:    <type>, <nodes> nodes, <elements> <elemtype>
Fields:  <name> [shape] <unit>   (per array)
Capabilities: field_surfaces {formats, n_cases} / scalar_qoi {sources, n_cases}
         (from g0_audit; both present -> task_intent_required)
Task intent: <field | scalar | both>  (confirmed by user / assumed)
IDs:     <native id array>, mapping rules: ...
Masks:   <name> (definition)
Splits:  train/val/test = a/b/c (source: manifest)
Inputs:  <names>, dim <d>, numeric rank <r>, extremes per split
Constants: <gravity/ambient/...> (affine intercept required: yes/no)
Traps:   <numbered list applying to this dataset>
State space: order <n>, inputs <m>, outputs <p>, A <sparse|dense> (nnz <k>), E form <identity|descriptor>,
         sample time <dt>, poles Re[<min>, <max>], dead inputs <indices>; vendor ROMs <name/order/simulated relL2>
```
