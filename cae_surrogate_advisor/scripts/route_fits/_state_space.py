"""Loaders for first-order state-space inputs (``.mat`` / ``.npz`` / ``.red``).

Shared by the G0 audit (``state_space_audit.py``) and the Route F fitter
(``route_f_projection.py``).  Only numpy and scipy are imported here, so the
loader never drags pyMOR or a training framework into a diagnostic call.

Accepted layouts
----------------
``.mat``       Octave/MATLAB file with A/B/C[/D][/E] sparse or dense and
               optional ``input_names`` / ``output_names`` char arrays.
``.npz``       A/B/C[/D][/E] as dense arrays, ``scipy.sparse.save_npz`` keys
               (``A_data``/``A_indices``/``A_indptr``/``A_shape`` and an
               optional ``A_format`` = csc/csr/bsr -- without it a non-square
               matrix is inferred from ``len(indptr)`` (rows+1 -> csr,
               cols+1 -> csc), a symmetric square one is accepted (CSR and CSC
               then read the same operator) and any other square one is
               rejected as ambiguous; a file written by
               ``scipy.sparse.save_npz`` itself, with unprefixed keys, is read
               as A) or the Twin Builder structured COO triplets (fields
               ``row``/``col``/``data`` plus ``attributes.json`` or
               ``<key>_shape``).
``.red``       Ansys Twin Builder ROM Builder container: ``project_data.json``
               points at the full-order operators and ``project_model.json``
               lists the vendor ROMs with their fidelity tables.
"""
from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

STATE_SPACE_KEYS = ("A", "B", "C", "D", "E")
RED_PROJECT_TYPE = "STATESPACE"
_DENSE_LIMIT = 3000


class StateSpaceError(ValueError):
    """Raised when a state-space input cannot be read or is inconsistent."""


@dataclass
class VendorROM:
    """One reduced model shipped inside a ROM Builder ``.red`` container."""

    name: str
    kind: str
    order: int
    full_order: int | None = None
    stable_order: int | None = None
    fidelity: dict[str, dict[str, float]] = field(default_factory=dict)
    time_fidelity: float | None = None
    horizon: float | None = None
    zip_entry: str | None = None
    matrices: dict[str, np.ndarray] | None = None


@dataclass
class StateSpace:
    """Full-order first-order system ``E dx/dt = A x + B u``, ``y = C x + D u``."""

    A: Any
    B: Any
    C: Any
    D: np.ndarray
    E: Any | None
    input_names: list[str]
    output_names: list[str]
    source: Path
    source_kind: str
    sample_time: float | None = None
    vendors: list[VendorROM] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def order(self) -> int:
        return int(self.A.shape[0])

    @property
    def n_inputs(self) -> int:
        return int(self.B.shape[1])

    @property
    def n_outputs(self) -> int:
        return int(self.C.shape[0])


def _as_csc(matrix: Any) -> Any:
    if sp.issparse(matrix):
        return matrix.tocsc()
    return np.asarray(matrix)


def _names(value: Any, count: int, prefix: str) -> list[str]:
    if value is None:
        return [f"{prefix}{index}" for index in range(count)]
    array = np.asarray(value).reshape(-1)
    names = [str(item).strip() for item in array[:count]]
    return [name or f"{prefix}{index}" for index, name in enumerate(names)]


def _structured_shape(attrs: dict, key: str, triplets: np.ndarray) -> tuple[int, int]:
    sparse = (attrs.get("__sparse") or {}).get(key) or {}
    shape = sparse.get("shape")
    if isinstance(shape, list) and len(shape) == 2:
        return int(shape[0]), int(shape[1])
    rows = int(np.max(triplets["row"])) + 1 if len(triplets) else 0
    cols = int(np.max(triplets["col"])) + 1 if len(triplets) else 0
    return max(rows, 1), max(cols, 1)


_SPARSE_FORMATS = ("csc", "csr", "bsr")
# Keys ``scipy.sparse.save_npz`` writes for one matrix, without a per-matrix
# prefix; such a file can only describe A.
_SCIPY_SAVE_NPZ_KEYS = frozenset({"data", "indices", "indptr", "shape"})


def _sparse_from_prefixed_keys(payload: Any, key: str, prefix: str | None = None) -> Any:
    """Rebuild a matrix stored in the ``scipy.sparse.save_npz`` key layout.

    ``prefix`` defaults to ``<key>_`` (several matrices in one NPZ); an empty
    prefix reads a file written by ``scipy.sparse.save_npz`` itself.  Without
    ``<prefix>format`` a non-square matrix is inferred from ``len(indptr)``:
    ``rows + 1`` (and not ``cols + 1``) means csr, the other way round csc.
    A square matrix is ambiguous (CSR and CSC indptr have the same length): a
    symmetric one reads identically either way and is accepted, any other is
    rejected instead of silently loading ``A`` transposed.
    """
    prefix = f"{key}_" if prefix is None else prefix
    required = [f"{prefix}{part}" for part in ("data", "indices", "indptr", "shape")]
    missing = [name for name in required if name not in payload.files]
    if missing:
        raise StateSpaceError(
            f"sparse matrix {key!r} is missing {missing}; expected the "
            "A_data/A_indices/A_indptr/A_shape layout of scipy.sparse.save_npz"
        )
    shape_items = np.asarray(payload[f"{prefix}shape"]).reshape(-1)
    if shape_items.size != 2:
        raise StateSpaceError(
            f"sparse matrix {key!r} has shape {shape_items.tolist()}; expected a 2-D matrix"
        )
    shape = (int(shape_items[0]), int(shape_items[1]))
    indptr_length = int(np.asarray(payload[f"{prefix}indptr"]).size)
    format_key = f"{prefix}format"
    if format_key in payload.files:
        raw = np.asarray(payload[format_key]).reshape(-1)[0]
        fmt = (raw.decode("ascii") if isinstance(raw, bytes) else str(raw)).strip().lower()
    elif indptr_length == shape[0] + 1 and indptr_length != shape[1] + 1:
        fmt = "csr"
    elif indptr_length == shape[1] + 1 and indptr_length != shape[0] + 1:
        fmt = "csc"
    else:
        candidate = _build_sparse(payload, prefix, "csr", shape, key)
        if (candidate - candidate.T).nnz == 0:
            return candidate
        raise StateSpaceError(
            f"sparse matrix {key!r} is ambiguous: it has no {format_key!r}, its "
            f"indptr length {indptr_length} fits both csr and csc for shape {shape} and "
            f"the matrix is not symmetric; add {format_key} (csc/csr/bsr) to the file"
        )
    if fmt not in _SPARSE_FORMATS:
        raise StateSpaceError(
            f"sparse matrix {key!r} uses format {fmt!r}; re-save it with "
            f"format='csc' or 'csr' (supported: {', '.join(_SPARSE_FORMATS)})"
        )
    return _build_sparse(payload, prefix, fmt, shape, key)


def _build_sparse(payload: Any, prefix: str, fmt: str, shape: tuple[int, int], key: str) -> Any:
    """Call ``scipy.sparse.<fmt>_matrix`` and turn any scipy complaint into a
    ``StateSpaceError`` (for example a ``bsr`` file whose data is not 3-D), so
    directory loading can try the next candidate and the caller sees which
    matrix failed."""
    builder = getattr(sp, f"{fmt}_matrix")
    try:
        matrix = builder(
            (np.asarray(payload[f"{prefix}data"], dtype=float),
             np.asarray(payload[f"{prefix}indices"], dtype=np.int64),
             np.asarray(payload[f"{prefix}indptr"], dtype=np.int64)),
            shape=shape,
        )
    except Exception as error:
        raise StateSpaceError(
            f"sparse matrix {key!r} could not be rebuilt as {fmt} from its "
            f"data/indices/indptr arrays: {type(error).__name__}: {error}"
        ) from error
    return matrix.tocsc()


def load_npz_arrays(payload: Any) -> tuple[dict[str, Any], dict]:
    """Turn an NPZ payload into matrices and its ``attributes.json`` dict."""
    attrs: dict = {}
    raw_attrs = payload["attributes.json"] if "attributes.json" in payload.files else None
    if raw_attrs is not None:
        try:
            attrs = json.loads(bytes(raw_attrs).decode("utf8"))
        except Exception:  # attributes are advisory only
            attrs = {}
    matrices: dict[str, Any] = {}
    for key in STATE_SPACE_KEYS:
        prefix: str | None = None
        prefixed = f"{key}_data" in payload.files
        if (
            key == "A" and not prefixed and "A" not in payload.files
            and _SCIPY_SAVE_NPZ_KEYS <= set(payload.files)
        ):
            # ``scipy.sparse.save_npz`` names its keys data/indices/indptr/shape
            # without a matrix prefix; with neither A nor A_data present the
            # single matrix it describes can only be A.
            prefix, prefixed = "", True
        if key not in payload.files:
            if prefixed:
                matrices[key] = _sparse_from_prefixed_keys(payload, key, prefix)
            continue
        value = payload[key]
        if (
            isinstance(value, np.ndarray)
            and value.dtype.fields is not None
            and {"row", "col", "data"} <= set(value.dtype.fields)
        ):
            rows, cols = _structured_shape(attrs, key, value)
            matrices[key] = sp.coo_matrix(
                (np.asarray(value["data"], dtype=float),
                 (np.asarray(value["row"], dtype=np.int64),
                  np.asarray(value["col"], dtype=np.int64))),
                shape=(rows, cols),
            ).tocsc()
        elif prefixed:
            matrices[key] = _sparse_from_prefixed_keys(payload, key, prefix)
        else:
            array = np.asarray(value, dtype=float)
            if f"{key}_shape" in payload.files:
                array = array.reshape(tuple(int(item) for item in payload[f"{key}_shape"]))
            matrices[key] = array
    return matrices, attrs


def _check(matrices: dict[str, Any]) -> None:
    missing = [key for key in ("A", "B", "C") if key not in matrices]
    if missing:
        raise StateSpaceError(f"state-space input is missing {missing}")
    n = matrices["A"].shape[0]
    if matrices["A"].shape[1] != n:
        raise StateSpaceError(f"A must be square, got {matrices['A'].shape}")
    if matrices["B"].shape[0] != n:
        raise StateSpaceError(f"B has {matrices['B'].shape[0]} rows, expected {n}")
    if matrices["C"].shape[1] != n:
        raise StateSpaceError(f"C has {matrices['C'].shape[1]} columns, expected {n}")
    if "D" not in matrices:
        matrices["D"] = np.zeros((matrices["C"].shape[0], matrices["B"].shape[1]))
    if matrices["D"].shape != (matrices["C"].shape[0], matrices["B"].shape[1]):
        raise StateSpaceError(
            f"D must be {matrices['C'].shape[0]}x{matrices['B'].shape[1]}, "
            f"got {matrices['D'].shape}"
        )
    if "E" in matrices and matrices["E"].size == 0:
        del matrices["E"]


def _assemble(
    matrices: dict[str, Any], source: Path, kind: str,
    input_names: Any = None, output_names: Any = None,
) -> StateSpace:
    _check(matrices)
    m = int(matrices["B"].shape[1])
    p = int(matrices["C"].shape[0])
    return StateSpace(
        A=_as_csc(matrices["A"]),
        B=_as_csc(matrices["B"]),
        C=_as_csc(matrices["C"]),
        D=(
            matrices["D"].toarray() if sp.issparse(matrices["D"])
            else np.asarray(matrices["D"], dtype=float)
        ),
        E=_as_csc(matrices["E"]) if "E" in matrices else None,
        input_names=_names(input_names, m, "u"),
        output_names=_names(output_names, p, "y"),
        source=source,
        source_kind=kind,
    )


def load_mat(path: Path) -> StateSpace:
    from scipy.io import loadmat

    wanted = [*STATE_SPACE_KEYS, "input_names", "output_names"]
    try:
        raw = loadmat(str(path), variable_names=wanted)
    except NotImplementedError as exc:
        raise StateSpaceError(
            f"{path.name} is a MAT v7.3 (HDF5) file, which scipy.io.loadmat "
            "cannot read; export A/B/C[/D][/E] as .npz or re-save as MAT v7/v5"
        ) from exc
    except (ValueError, OSError) as exc:
        raise StateSpaceError(f"{path.name} is not a readable MAT file: {exc}") from exc
    matrices = {
        key: raw[key] for key in STATE_SPACE_KEYS
        if key in raw and (sp.issparse(raw[key]) or np.asarray(raw[key]).size)
    }
    return _assemble(
        matrices, path, "mat",
        raw.get("input_names"), raw.get("output_names"),
    )


class _ZipPayload:
    """``NpzFile``-like view over a zip whose members are ``.npy`` files."""

    def __init__(self, raw: bytes) -> None:
        self._archive = zipfile.ZipFile(io.BytesIO(raw))
        self._members = set(self._archive.namelist())
        self._cache: dict[str, Any] = {}
        self.files = [
            name[:-4] if name.endswith(".npy") else name
            for name in self._archive.namelist() if not name.endswith("/")
        ]

    def __contains__(self, key: object) -> bool:
        return key in self.files

    def get(self, key: str, default: Any = None) -> Any:
        return self[key] if key in self.files else default

    def __getitem__(self, key: str) -> Any:
        if key not in self._cache:
            member = f"{key}.npy" if f"{key}.npy" in self._members else key
            raw = self._archive.read(member)
            if member.endswith(".npy"):
                self._cache[key] = np.load(io.BytesIO(raw), allow_pickle=False)
            else:
                self._cache[key] = np.frombuffer(raw, dtype=np.uint8)
        return self._cache[key]

    def close(self) -> None:
        self._archive.close()


def _sample_time(attrs: dict, explicit: Any) -> float | None:
    value = explicit if explicit is not None else attrs.get("sample_time")
    try:
        sample_time = float(np.asarray(value).reshape(-1)[0])
    except (TypeError, ValueError, IndexError):
        return None
    return sample_time if sample_time > 0.0 else None


def _offsets(payload: Any, key: str) -> np.ndarray:
    if key not in payload.files:
        return np.zeros(0)
    return np.asarray(payload[key], dtype=float).reshape(-1)


def load_npz_file(path: Path) -> StateSpace:
    """Load a standalone ``.npz`` holding A/B/C[/D][/E]."""
    try:
        payload = np.load(str(path), allow_pickle=False)
    except Exception as error:
        raise StateSpaceError(f"{path.name} is not a readable NPZ: {error}") from error
    try:
        matrices, attrs = load_npz_arrays(payload)
        names = {
            key: payload[key]
            for key in ("input_names", "output_names", "sample_time")
            if key in payload.files
        }
        offsets = {key: _offsets(payload, key) for key in ("input_offsets", "output_offsets")}
    finally:
        payload.close()
    if not {"A", "B", "C"} <= set(matrices):
        raise StateSpaceError(f"{path.name} does not contain A/B/C state-space matrices")
    system = _assemble(
        matrices, path, "npz", names.get("input_names"), names.get("output_names"),
    )
    system.sample_time = _sample_time(attrs, names.get("sample_time"))
    system.meta["attributes"] = attrs
    system.meta.update(offsets)
    return system


def _label_names(value: Any, count: int, prefix: str) -> list[str] | None:
    if isinstance(value, (list, tuple, np.ndarray)) and len(value) == count:
        return _names(value, count, prefix)
    return None


def _fidelity_table(res_list: Any) -> dict[str, dict[str, float]]:
    """Normalize vendor ``res_list`` to ``{input: {output: fidelity_pct}}``.

    Multi-input tables are keyed ``input -> output``; single-input tables
    (balanced truncation) are keyed by output only and land under ``"*"``.
    """
    table: dict[str, dict[str, float]] = {}
    for block in res_list or []:
        if not isinstance(block, dict):
            continue
        for outer, inner in block.items():
            if not isinstance(inner, dict):
                continue
            if "fidelity" in inner:
                table.setdefault("*", {})[str(outer).strip()] = float(inner["fidelity"])
                continue
            for output, metric in inner.items():
                if isinstance(metric, dict) and "fidelity" in metric:
                    table.setdefault(str(outer).strip(), {})[str(output).strip()] = (
                        float(metric["fidelity"])
                    )
    return table


_VENDOR_KEYS = (
    ("Ar", "Br", "Cr", "Dr", "Er"),
    ("A_red", "B_red", "C_red", "D_red"),
    ("A_min", "B_min", "C_min", "D_min"),
)


def _vendor_matrices(raw: bytes) -> dict[str, np.ndarray] | None:
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        members = set(archive.namelist())
        for group in _VENDOR_KEYS:
            if not all(f"{name}.npy" in members for name in group[:3]):
                continue
            matrices: dict[str, np.ndarray] = {}
            for key, name in zip(STATE_SPACE_KEYS, group):
                if f"{name}.npy" in members:
                    matrices[key] = np.load(
                        io.BytesIO(archive.read(f"{name}.npy")), allow_pickle=False,
                    )
            return matrices
    return None


def load_red(path: Path) -> StateSpace:
    """Load a Twin Builder ROM Builder ``.red`` container (FOM + vendor ROMs)."""
    if not zipfile.is_zipfile(path):
        raise StateSpaceError(f"{path.name} is not a ROM Builder container")
    with zipfile.ZipFile(path) as archive:
        members = set(archive.namelist())
        for required in ("project_config.json", "project_data.json"):
            if required not in members:
                raise StateSpaceError(f"{path.name} lacks {required}")
        config = json.loads(archive.read("project_config.json"))
        if str(config.get("project_type", "")).upper() != RED_PROJECT_TYPE:
            raise StateSpaceError(
                f"{path.name} project_type {config.get('project_type')!r} "
                f"is not {RED_PROJECT_TYPE}"
            )
        data = json.loads(archive.read("project_data.json"))
        entries = [
            (key, value) for key, value in data.items()
            if key != "id_count" and isinstance(value, dict)
        ]
        if not entries:
            raise StateSpaceError(f"{path.name} has no full-order data set")
        training = [item for item in entries if str(item[1].get("tag", "")).upper() == "TRAINING"]
        entry = (training or entries)[0][1]
        local = str(entry.get("local_file") or config.get("data_file") or "").replace("\\", "/")
        if local not in members:
            raise StateSpaceError(f"{path.name} lacks the data file {local!r}")
        payload = _ZipPayload(archive.read(local))
        try:
            matrices, attrs = load_npz_arrays(payload)
            names = {
                key: payload[key]
                for key in ("input_names", "output_names", "sample_time")
                if key in payload.files
            }
            offsets = {key: _offsets(payload, key) for key in ("input_offsets", "output_offsets")}
        finally:
            payload.close()
        if not {"A", "B", "C"} <= set(matrices):
            raise StateSpaceError(f"{path.name} data file lacks A/B/C matrices")
        system = _assemble(
            matrices, path, "red", names.get("input_names"), names.get("output_names"),
        )
        system.sample_time = _sample_time(attrs, names.get("sample_time"))
        system.meta["attributes"] = attrs
        system.meta.update(offsets)
        system.meta["dataset"] = {
            key: entry.get(key) for key in ("name", "tag", "s_type", "is_sparse", "size")
        }

        vendors: list[VendorROM] = []
        if "project_model.json" in members:
            models = json.loads(archive.read("project_model.json"))
            for key, item in models.items():
                if key == "id_count" or not isinstance(item, dict):
                    continue
                vendor = VendorROM(
                    name=str(item.get("m_name", key)),
                    kind=str(item.get("m_type", "")),
                    order=int(item.get("m_order") or 0),
                    full_order=item.get("init_order"),
                    stable_order=item.get("n_stable"),
                    fidelity=_fidelity_table(item.get("res_list")),
                    time_fidelity=item.get("t_fidelity"),
                    horizon=item.get("tf"),
                )
                zip_entry = str(item.get("zip_file") or "").replace("\\", "/")
                if zip_entry in members:
                    vendor.zip_entry = zip_entry
                    vendor.matrices = _vendor_matrices(archive.read(zip_entry))
                vendors.append(vendor)
        system.vendors = vendors

    # Names: labels first, then aliases, then the vendor model declaration.
    default_inputs = [f"u{index}" for index in range(system.n_inputs)]
    default_outputs = [f"y{index}" for index in range(system.n_outputs)]
    if system.input_names == default_inputs:
        for candidate in (entry.get("u_label"), entry.get("u_alias")):
            resolved = _label_names(candidate, system.n_inputs, "u")
            if resolved:
                system.input_names = resolved
                break
    if system.output_names == default_outputs:
        for candidate in (entry.get("y_label"), entry.get("y_alias")):
            resolved = _label_names(candidate, system.n_outputs, "y")
            if resolved:
                system.output_names = resolved
                break
    if vendors and vendors[0].fidelity:
        table = vendors[0].fidelity
        if not ("*" in table and system.n_inputs == 1):
            inputs = [key for key in table if key != "*"]
            if len(inputs) == system.n_inputs and inputs != system.input_names:
                system.input_names = inputs
        outputs = list(dict.fromkeys(out for row in table.values() for out in row))
        if len(outputs) == system.n_outputs and outputs != system.output_names:
            system.output_names = outputs
    return system


def _diagonal(matrix: Any) -> tuple[bool, np.ndarray]:
    """Return ``(is_diagonal, diagonal)`` for a sparse or dense matrix."""
    if sp.issparse(matrix):
        diagonal = np.asarray(matrix.diagonal(), dtype=float)
        if (matrix - sp.diags(diagonal)).nnz == 0:
            return True, diagonal
        return False, diagonal
    dense = np.asarray(matrix, dtype=float)
    diagonal = np.diag(dense).copy()
    if np.count_nonzero(dense - np.diag(diagonal)) == 0:
        return True, diagonal
    return False, diagonal


def dead_inputs(system: StateSpace) -> list[int]:
    """Input columns whose B norm is numerically zero relative to the largest."""
    if sp.issparse(system.B):
        b_norms = np.sqrt(np.asarray(system.B.multiply(system.B).sum(axis=0)).reshape(-1))
    else:
        b_norms = np.linalg.norm(np.asarray(system.B, dtype=float), axis=0)
    threshold = 1e-12 * max(float(b_norms.max()) if b_norms.size else 1.0, 1.0)
    return [int(index) for index, value in enumerate(b_norms) if value <= threshold]


def dead_outputs(system: StateSpace) -> list[int]:
    """Output rows whose C and D norms are both numerically zero relative to the largest.

    Such an output is structurally zero for every input, which is different
    from an output that merely stays zero inside a too-short validation
    horizon; the fitter drops the former and reports the latter as an
    unresolved (input, output) pair.
    """
    if sp.issparse(system.C):
        c_norms = np.sqrt(np.asarray(system.C.multiply(system.C).sum(axis=1)).reshape(-1))
    else:
        c_norms = np.linalg.norm(np.asarray(system.C, dtype=float), axis=1)
    d_dense = np.asarray(system.D, dtype=float)
    d_norms = np.linalg.norm(d_dense, axis=1) if d_dense.size else np.zeros(system.n_outputs)
    c_threshold = 1e-12 * max(float(c_norms.max()) if c_norms.size else 1.0, 1.0)
    d_threshold = 1e-12 * max(float(d_norms.max()) if d_norms.size else 1.0, 1.0)
    return [
        int(index) for index in range(system.n_outputs)
        if c_norms[index] <= c_threshold and d_norms[index] <= d_threshold
    ]


def describe(system: StateSpace) -> dict:
    """G0 capability report for a full-order state-space input (no pyMOR)."""
    e_form, e_condition = "identity", None
    e_invertible: bool | None = True
    if system.E is not None:
        is_diagonal, diagonal = _diagonal(system.E)
        if is_diagonal:
            e_form = "diagonal"
            nonzero = np.abs(diagonal[diagonal != 0.0])
            e_invertible = bool(nonzero.size == diagonal.size)
            e_condition = float(nonzero.max() / nonzero.min()) if nonzero.size else None
        elif system.order <= _DENSE_LIMIT:
            e_form = "dense"
            dense = system.E.toarray() if sp.issparse(system.E) else np.asarray(system.E)
            sign, logdet = np.linalg.slogdet(dense)
            e_invertible = bool(sign != 0.0 and np.isfinite(logdet))
        else:
            e_form = "sparse_general"
            e_invertible = None
    dead = dead_inputs(system)
    dead_out = dead_outputs(system)
    if sp.issparse(system.A):
        a_symmetric = bool((system.A - system.A.T).nnz == 0)
    else:
        a_symmetric = bool(np.allclose(np.asarray(system.A), np.asarray(system.A).T))
    offsets_nonzero = any(
        np.any(np.abs(system.meta.get(key, np.zeros(0))) > 0.0)
        for key in ("input_offsets", "output_offsets")
    )
    if system.E is None:
        standardization = "identity"
    elif e_form == "diagonal" and e_invertible:
        standardization = "row_scaling"
    elif e_form == "dense" and e_invertible:
        standardization = "dense_solve"
    else:
        standardization = None
    report = {
        "order": system.order,
        "n_inputs": system.n_inputs,
        "n_outputs": system.n_outputs,
        "source_kind": system.source_kind,
        "sparse": bool(sp.issparse(system.A)),
        "a_nnz": int(system.A.nnz) if sp.issparse(system.A) else int(system.order ** 2),
        "a_symmetric": a_symmetric,
        "E_form": e_form,
        "E_invertible": e_invertible,
        "E_condition_number": e_condition,
        "dead_inputs": dead,
        "live_inputs": [index for index in range(system.n_inputs) if index not in dead],
        "dead_outputs": dead_out,
        "live_outputs": [index for index in range(system.n_outputs) if index not in dead_out],
        "input_names": system.input_names,
        "output_names": system.output_names,
        "sample_time": system.sample_time,
        "affine_offsets_nonzero": bool(offsets_nonzero),
        "vendor_roms": [
            {
                "name": vendor.name,
                "kind": vendor.kind,
                "order": vendor.order,
                "full_order": vendor.full_order,
                "n_stable": vendor.stable_order,
                "time_fidelity_pct": vendor.time_fidelity,
                "horizon": vendor.horizon,
                "matrices_loaded": vendor.matrices is not None,
            }
            for vendor in system.vendors
        ],
        "standardization": standardization,
    }
    return report


def standardize(system: StateSpace) -> StateSpace:
    """Return an equivalent standard-form system ``dx/dt = A x + B u``.

    Diagonal ``E`` is removed by row scaling; small dense ``E`` by a direct
    solve.  Large non-diagonal ``E`` is refused with guidance instead of
    silently forming a dense inverse.
    """
    meta = dict(system.meta)
    if system.E is None:
        meta["standardization"] = "identity"
        return replace(system, meta=meta)
    is_diagonal, diagonal = _diagonal(system.E)
    if is_diagonal:
        if np.any(diagonal == 0.0):
            raise StateSpaceError("E has zero diagonal entries; the system is singular")
        inverse = sp.diags(1.0 / diagonal)
        # ``dia @ ndarray`` returns a dense ndarray (no ``.tocsc``), while
        # ``dia @ sparse`` returns a sparse matrix; both must end up CSC.
        a = sp.csc_matrix(inverse @ system.A)
        b = sp.csc_matrix(inverse @ system.B)
        meta["standardization"] = "row_scaling"
        meta["E_condition_number"] = float(np.abs(diagonal).max() / np.abs(diagonal).min())
    elif system.order <= _DENSE_LIMIT:
        dense_e = system.E.toarray() if sp.issparse(system.E) else np.asarray(system.E)
        dense_a = system.A.toarray() if sp.issparse(system.A) else np.asarray(system.A)
        dense_b = system.B.toarray() if sp.issparse(system.B) else np.asarray(system.B)
        a = sp.csc_matrix(np.linalg.solve(dense_e, dense_a))
        b = sp.csc_matrix(np.linalg.solve(dense_e, dense_b))
        meta["standardization"] = "dense_solve"
    else:
        raise StateSpaceError(
            f"E is a non-diagonal {system.order}x{system.order} matrix; "
            "standardization needs a dense solve, which is capped at "
            f"{_DENSE_LIMIT} states. Supply E=I or a diagonal E."
        )
    return replace(system, A=a, B=b, E=None, meta=meta)


def load_state_space(source: str | Path, *, vendors: bool = True) -> StateSpace:
    """Dispatch a file or directory to the matching loader.

    Directory priority: ``.mat`` -> ``.npz`` with A/B/C -> ``.red``.  A
    sibling ``.red`` is attached as the vendor baseline when ``vendors`` is
    set.
    """
    path = Path(source).expanduser()
    if path.is_dir():
        files = sorted(item for item in path.iterdir() if item.is_file())
        by_suffix = {
            suffix: [item for item in files if item.suffix.lower() == suffix]
            for suffix in (".mat", ".npz", ".red")
        }
        mats, npzs, reds = by_suffix[".mat"], by_suffix[".npz"], by_suffix[".red"]
        if mats:
            system = load_mat(mats[0])
        elif npzs:
            errors: list[str] = []
            loaded: StateSpace | None = None
            for candidate in npzs:
                try:
                    loaded = load_npz_file(candidate)
                    break
                except StateSpaceError as error:
                    errors.append(f"{candidate.name}: {error}")
            if loaded is None:
                raise StateSpaceError("; ".join(errors) or "no NPZ with A/B/C matrices")
            system = loaded
        elif reds:
            return load_red(reds[0])
        else:
            raise StateSpaceError(
                f"{path} has no .mat/.npz/.red state-space input"
            )
        if vendors:
            for candidate in reds:
                try:
                    attached = load_red(candidate)
                except StateSpaceError:
                    continue
                if any(item.full_order in (None, system.order) for item in attached.vendors):
                    system.vendors = attached.vendors
                    system.meta["vendor_source"] = str(candidate)
                    break
        return system
    if not path.is_file():
        raise StateSpaceError(f"{path} is not a file")
    suffix = path.suffix.lower()
    if suffix == ".mat":
        return load_mat(path)
    if suffix == ".npz":
        return load_npz_file(path)
    if suffix == ".red":
        return load_red(path)
    raise StateSpaceError(f"unsupported state-space input {path.suffix!r}")
