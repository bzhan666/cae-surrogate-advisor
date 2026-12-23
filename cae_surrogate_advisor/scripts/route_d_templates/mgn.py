"""Built-in Route D template: MeshGraphNet operator over a k-NN point graph.

Dual role:
- training entrypoint: ``run(config)`` / ``main(config)``
- package builder: ``build_model(**kwargs)`` loaded by
  ``import_neural_operator.py`` (architecture.json builder =
  ``entry_mgn:build_model``).

Data contract
-------------
Same as geotransolver_crash.py.  Primary: a directory of samples; every
sample directory holds one ``.vtp`` file and a ``params.json`` with numeric
design parameters.  Point arrays are named ``<field>_t<time>``;
``time_index=-1`` selects the last step and ``time_index=all`` keeps every
step.  Secondary: an advisor npz with ``coords`` [N,3], ``mu`` [n,d] and
``y`` [n,N,C] or [n,N,T,C].  All samples must share one point order.

Model
-----
One symmetric k-NN graph is built on the normalized coordinates and reused
for every sample.  PhysicsNeMo's ``MeshGraphNet`` receives node features
``[x, y, z, params]`` and edge features ``[dx, dy, dz, distance]``; the
decoder output is reshaped to ``[N, T, C]`` and rescaled by the per-channel
training RMS, so the exported model takes physical coordinates/parameters
and returns physical fields.

The template only imports stdlib, numpy, scipy, torch and physicsnemo (pip
name ``nvidia-physicsnemo``); pyvista is needed for VTP input.  MeshGraphNet
additionally needs torch_geometric and torch_scatter (both are in the
PhysicsNeMo container image); ``_import_operator`` reports that requirement
when PyG is absent, and ``extra_runtime_requirements`` names them for the
exported package.  torch_scatter wheels come from the PyG index matching the
installed torch (https://data.pyg.org/whl/), not from PyPI.
PhysicsNeMo 2.0's radius search reads ``warp.context`` at import time and
Warp 1.13 removed it, so ``warp-lang<1.13`` is declared as well.  That bound
is an API constraint rather than the training machine's version, and
import_neural_operator.py keeps it verbatim in the exported requirements.
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

# pip distributions the exported package needs that an import scan of this
# file cannot see (torch_scatter is imported inside physicsnemo).  Read with
# AST by import_neural_operator.py and merged into
# inference/requirements.txt and manifest runtime_requirements.packages.
extra_runtime_requirements = [
    "nvidia-physicsnemo",
    "warp-lang<1.13",
    "torch-geometric",
    "torch-scatter",
]

DEFAULTS: dict[str, Any] = {
    "epochs": 1,
    "lr": 1e-4,
    "weight_decay": 0.0,
    "seed": 0,
    "message_passing_steps": 15,
    "n_hidden": 128,
    "n_layers": 2,
    "k_neighbors": 8,
    "time_index": -1,
    "fields": "",
    "val_fraction": 0.1,
    "deployable_rel_rmse": 0.05,
    "grad_clip": 1.0,
    "stats_samples": 8,
    "device": "auto",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _finite(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_finite(value), indent=2, allow_nan=False), encoding="utf8"
    )


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _cfg(config: dict, key: str) -> Any:
    params = config.get("params") or {}
    return params.get(key, DEFAULTS.get(key))


def _int(config: dict, key: str) -> int:
    try:
        return int(_cfg(config, key))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"param {key!r} must be an integer") from exc


def _float(config: dict, key: str) -> float:
    try:
        return float(_cfg(config, key))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"param {key!r} must be a number") from exc


def _list_vtp_samples(data_dir: Path) -> list[tuple[Path, Path]]:
    files: list[Path] = []
    for pattern in ("*.vtp", "*/*.vtp", "*/*/*.vtp"):
        files.extend(data_dir.glob(pattern))
    by_dir: dict[Path, list[Path]] = {}
    for item in files:
        by_dir.setdefault(item.parent, []).append(item)
    samples: list[tuple[Path, Path]] = []
    for parent, items in sorted(by_dir.items(), key=lambda pair: str(pair[0])):
        params_path = parent / "params.json"
        if params_path.is_file():
            samples.append((sorted(items)[0], params_path))
    return samples


def _parse_stamp(text: str) -> float | None:
    """Accept ``t0``, ``t12`` and the SHIFT-Crash style ``t0.120`` stamps."""
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _select_times(times: list[float], time_index: Any) -> list[float]:
    ordered = sorted(times)
    text = str(time_index).strip().lower()
    if text == "all":
        return ordered
    try:
        index = int(text)
    except ValueError as exc:
        raise ValueError(
            f"time_index must be an integer or 'all', got {time_index!r}"
        ) from exc
    try:
        return [ordered[index]]
    except IndexError as exc:
        raise ValueError(
            f"time_index {index} is out of range for {len(ordered)} steps"
        ) from exc


def _same_steps(left: list[float], right: list[float]) -> bool:
    """Whether two samples selected the same time steps (1e-9 relative)."""
    return len(left) == len(right) and all(
        abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(a)), abs(float(b)))
        for a, b in zip(left, right)
    )


def _format_steps(steps: dict[str, list[float]]) -> str:
    return ", ".join(
        f"{field}={[float(s) for s in steps[field]]}" for field in sorted(steps)
    )


def _load_vtp_sample(
    mesh_path: Path,
    params_path: Path,
    time_index: Any,
    field_filter: set[str],
) -> tuple[
    np.ndarray, np.ndarray, list[str], dict[str, Any], list[float], dict[str, list[float]]
]:
    try:
        import pyvista as pv  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "pyvista is required to read VTP samples: pip install pyvista"
        ) from exc
    mesh = pv.read(str(mesh_path))
    coords = np.asarray(mesh.points, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"{mesh_path}: expected 3-D points, got {coords.shape}")
    grouped: dict[str, dict[float, np.ndarray]] = {}
    for key in mesh.point_data.keys():
        field, sep, stamp = key.rpartition("_t")
        if not sep:
            continue
        step = _parse_stamp(stamp)
        if step is None:
            continue
        if field_filter and field not in field_filter:
            continue
        grouped.setdefault(field, {})[step] = np.asarray(
            mesh.point_data[key], dtype=np.float64
        )
    if not grouped:
        raise ValueError(
            f"{mesh_path}: no point arrays named '<field>_t<time>'; "
            "available arrays: " + ", ".join(mesh.point_data.keys())
        )
    times = sorted(set().union(*(group.keys() for group in grouped.values())))
    selected = _select_times(times, time_index)
    field_steps = {field: sorted(group.keys()) for field, group in grouped.items()}
    channels: list[str] = []
    step_blocks: list[np.ndarray] = []
    for step in selected:
        field_arrays: list[np.ndarray] = []
        step_channels: list[str] = []
        for field in sorted(grouped):
            if step not in grouped[field]:
                raise ValueError(
                    f"{mesh_path}: field {field!r} has no step t{step}; the "
                    "fields of this sample cover different time steps ("
                    + _format_steps(field_steps)
                    + f"); selected steps {[float(s) for s in selected]} "
                    f"(time_index={time_index!r}). Every field must be present "
                    "at every selected step: export all fields at all steps, or "
                    "restrict fields=<subset> / time_index=<one step>"
                )
            array = np.asarray(grouped[field][step], dtype=np.float64)
            if array.ndim == 1:
                array = array[:, None]
            if array.ndim != 2 or array.shape[0] != coords.shape[0]:
                raise ValueError(
                    f"{mesh_path}: array {field}_t{step} has shape "
                    f"{array.shape}; expected ({coords.shape[0]}, k)"
                )
            for component in range(array.shape[1]):
                step_channels.append(f"{field}_{component}")
            field_arrays.append(array)
        if not channels:
            channels = step_channels
        elif step_channels != channels:
            raise ValueError(
                f"{mesh_path}: step t{step} has channels {step_channels}; "
                f"expected {channels}"
            )
        step_blocks.append(np.concatenate(field_arrays, axis=1))
    # [N, T, C]: one block per time step, fields/components inside it.
    values = np.stack(step_blocks, axis=1)
    return coords, values, channels, _read_json(params_path), selected, field_steps


def _load_vtp_dataset(data_dir: Path, config: dict) -> dict[str, Any]:
    samples = _list_vtp_samples(data_dir)
    if not samples:
        raise ValueError(
            f"{data_dir}: no sample directories with a .vtp file and "
            "params.json were found"
        )
    time_index = _cfg(config, "time_index")
    field_filter = {
        name.strip()
        for name in str(_cfg(config, "fields") or "").split(",")
        if name.strip()
    }
    coords = None
    channels: list[str] = []
    params_names: list[str] = []
    params_keys: list[str] = []
    ignored_param_keys: list[str] = []
    param_rows: list[list[float]] = []
    targets: list[np.ndarray] = []
    time_values: list[float] = []
    reference_name = ""
    reference_steps: dict[str, list[float]] = {}
    for mesh_path, params_path in samples:
        sample_coords, values, sample_channels, params, _times, field_steps = (
            _load_vtp_sample(mesh_path, params_path, time_index, field_filter)
        )
        if coords is None:
            coords = sample_coords
            channels = sample_channels
            reference_name = mesh_path.parent.name or mesh_path.stem
            reference_steps = field_steps
            params_keys = list(params.keys())
            params_names = list(params_keys)
            ignored_param_keys = [
                name for name in params_names
                if isinstance(params[name], bool) or not isinstance(params[name], (int, float))
            ]
            params_names = [name for name in params_names if name not in ignored_param_keys]
            if not params_names:
                raise ValueError(
                    f"{params_path}: params.json has no numeric parameters"
                )
            time_values = [float(step) for step in _times]
        else:
            # Steps are matched by position across samples; a sample with a
            # missing or extra step must fail here instead of misaligning
            # the targets silently.
            if not _same_steps(_times, time_values):
                raise ValueError(
                    f"{mesh_path}: time steps {[float(s) for s in _times]} "
                    f"differ from {time_values} of sample {reference_name!r}; "
                    "per-field steps: " + _format_steps(field_steps)
                    + " (reference: " + _format_steps(reference_steps) + "); "
                    "every sample must carry the same '<field>_t<time>' arrays"
                )
            if sample_coords.shape != coords.shape:
                raise ValueError(
                    f"{mesh_path}: {sample_coords.shape[0]} points, expected "
                    f"{coords.shape[0]}; resample every sample to one common "
                    "point order first (the operator assumes node-aligned data)"
                )
            if sample_channels != channels:
                raise ValueError(
                    f"{mesh_path}: channels {sample_channels} differ from "
                    f"{channels}"
                )
            if list(params.keys()) != params_keys:
                raise ValueError(
                    f"{params_path}: parameter keys {list(params)} differ "
                    f"from {params_keys}"
                )
        row = [float(params[name]) for name in params_names]
        param_rows.append(row)
        targets.append(values)
    return {
        "coords": coords,
        "params": np.asarray(param_rows, dtype=np.float64),
        "params_names": params_names,
        "ignored_param_keys": ignored_param_keys,
        "targets": np.stack(targets),
        "channels": channels,
        "time_values": time_values,
        "source": "vtp",
    }


def _load_npz_dataset(data_dir: Path) -> dict[str, Any]:
    path = data_dir if data_dir.is_file() else None
    if path is None:
        candidates = sorted(data_dir.glob("*.npz"))
        if len(candidates) != 1:
            raise ValueError(
                f"{data_dir}: expected one advisor .npz file, found "
                f"{len(candidates)}"
            )
        path = candidates[0]
    data = np.load(path, allow_pickle=False)
    missing = [name for name in ("coords", "mu", "y") if name not in data]
    if missing:
        raise ValueError(
            f"{path}: missing arrays {missing}; the advisor npz must contain "
            "coords [N,3], mu [n,d] and y [n,N,C] or [n,N,T,C]"
        )
    coords = np.asarray(data["coords"], dtype=np.float64)
    params = np.asarray(data["mu"], dtype=np.float64)
    targets = np.asarray(data["y"], dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"{path}: coords must have shape [N,3]")
    if targets.ndim == 3:
        targets = targets[:, :, None, :]
    if targets.ndim != 4 or targets.shape[1] != coords.shape[0]:
        raise ValueError(
            f"{path}: y must have shape [n,N,C] or [n,N,T,C]; got "
            f"{np.asarray(data['y']).shape}"
        )
    channels = (
        [str(item) for item in data["field_names"]]
        if "field_names" in data
        else [f"field_{index}" for index in range(targets.shape[-1])]
    )
    params_names = (
        [str(item) for item in data["input_names"]]
        if "input_names" in data
        else [f"p{index}" for index in range(params.shape[1])]
    )
    return {
        "coords": coords,
        "params": params,
        "params_names": params_names,
        "targets": targets,
        "channels": channels,
        "source": str(path),
    }


def _load_dataset(config: dict) -> dict[str, Any]:
    data_dir = Path(str(config.get("data_dir") or "")).expanduser()
    if not data_dir.exists():
        raise ValueError(f"data_dir not found: {data_dir}")
    if data_dir.is_file() and data_dir.suffix.lower() == ".npz":
        return _load_npz_dataset(data_dir)
    if list(data_dir.glob("*.npz")) and not _list_vtp_samples(data_dir):
        return _load_npz_dataset(data_dir)
    return _load_vtp_dataset(data_dir, config)


def _split(n_samples: int, val_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    indices = list(range(n_samples))
    random.Random(seed).shuffle(indices)
    if n_samples < 2 or val_fraction <= 0:
        return indices, indices[:1]
    n_val = max(1, min(n_samples - 1, int(round(n_samples * val_fraction))))
    return indices[n_val:], indices[:n_val]


def _stats(
    coords: np.ndarray,
    params: np.ndarray,
    targets: np.ndarray,
    train_idx: list[int],
    stats_samples: int,
) -> dict[str, list[float]]:
    count = max(1, min(int(stats_samples), coords.shape[0]))
    coords_mean = coords[:count].mean(axis=0)
    coords_std = coords[:count].std(axis=0)
    coords_std[coords_std < 1e-12] = 1.0
    train_params = params[train_idx]
    params_mean = train_params.mean(axis=0)
    params_std = train_params.std(axis=0)
    params_std[params_std < 1e-12] = 1.0
    train_targets = targets[train_idx]
    rms = np.sqrt(np.mean(train_targets ** 2, axis=(0, 1, 2)))
    rms[rms < 1e-12] = 1.0
    return {
        "coords_mean": coords_mean.tolist(),
        "coords_std": coords_std.tolist(),
        "params_mean": params_mean.tolist(),
        "params_std": params_std.tolist(),
        "target_rms": rms.tolist(),
    }


def _knn_edges(coords_norm: np.ndarray, k: int) -> np.ndarray:
    """Symmetric k-NN edge index [2, E] (int64) on normalized coordinates.

    Every node keeps its ``k`` nearest neighbours; edges are symmetrized and
    de-duplicated, so a node can end up with more than ``k`` edges.
    """
    from scipy.spatial import cKDTree  # noqa: PLC0415

    points = np.asarray(coords_norm, dtype=np.float64)
    n_points = int(points.shape[0])
    if n_points < 2:
        raise ValueError("k-NN graph needs at least two points")
    k = max(1, min(int(k), n_points - 1))
    _distances, neighbours = cKDTree(points).query(points, k=k + 1)
    source = np.repeat(np.arange(n_points, dtype=np.int64), k)
    target = neighbours[:, 1:].reshape(-1).astype(np.int64)
    both = np.concatenate(
        [np.stack([source, target]), np.stack([target, source])], axis=1
    )
    keys = np.unique(both[0] * n_points + both[1])
    return np.stack([keys // n_points, keys % n_points]).astype(np.int64)


def _edge_features(coords_norm: np.ndarray, edge_index: np.ndarray) -> np.ndarray:
    """Edge features [E, 4]: relative displacement and distance."""
    source = np.asarray(edge_index[0], dtype=np.int64)
    target = np.asarray(edge_index[1], dtype=np.int64)
    delta = coords_norm[target] - coords_norm[source]
    distance = np.linalg.norm(delta, axis=1, keepdims=True)
    return np.concatenate([delta, distance], axis=1).astype(np.float64)


def _import_operator():
    """Return PhysicsNeMo's ``MeshGraphNet`` class or explain what is missing."""
    import importlib  # noqa: PLC0415

    try:
        graph_types = importlib.import_module(
            "physicsnemo.nn.module.gnn_layers.graph_types"
        )
    except Exception as exc:  # noqa: BLE001 - probe optional modules
        raise ImportError(
            "physicsnemo is required for the built-in MGN template: "
            "pip install nvidia-physicsnemo, or run_training(runner='docker')"
        ) from exc
    if not getattr(graph_types, "PYG_AVAILABLE", False):
        raise ImportError(
            "MeshGraphNet needs torch_geometric and torch_scatter, which are "
            "not importable here; install them against the running torch "
            "build, or run_training(runner='docker') to use the PhysicsNeMo "
            "image"
        )
    try:
        module = importlib.import_module("physicsnemo.models.meshgraphnet")
    except Exception as exc:  # noqa: BLE001 - probe optional modules
        raise ImportError(
            f"physicsnemo MeshGraphNet could not be imported: {exc}"
        ) from exc
    cls = getattr(module, "MeshGraphNet", None)
    if not inspect.isclass(cls):
        raise ImportError("physicsnemo.models.meshgraphnet has no MeshGraphNet")
    return cls


def _build_inner(
    hyper: dict[str, Any], params_dim: int, n_time: int, n_channels: int
):
    """Instantiate MeshGraphNet, keeping only the arguments it accepts."""
    cls = _import_operator()
    accepted = inspect.signature(cls.__init__).parameters
    n_hidden = int(hyper.get("n_hidden", DEFAULTS["n_hidden"]))
    n_layers = int(hyper.get("n_layers", DEFAULTS["n_layers"]))
    raw: dict[str, Any] = {
        "input_dim_nodes": 3 + int(params_dim),
        "input_dim_edges": 4,
        "output_dim": int(n_time) * int(n_channels),
        "processor_size": int(
            hyper.get("message_passing_steps", DEFAULTS["message_passing_steps"])
        ),
        "hidden_dim_processor": n_hidden,
        "num_layers_node_processor": n_layers,
        "num_layers_edge_processor": n_layers,
        "hidden_dim_node_encoder": n_hidden,
        "num_layers_node_encoder": n_layers,
        "hidden_dim_edge_encoder": n_hidden,
        "num_layers_edge_encoder": n_layers,
        "hidden_dim_node_decoder": n_hidden,
        "num_layers_node_decoder": n_layers,
        "aggregation": "sum",
    }
    kwargs = {key: value for key, value in raw.items() if key in accepted}
    return cls(**kwargs)


def _vector(stats: dict[str, Any], key: str, length: int, default: float) -> list[float]:
    value = stats.get(key)
    if value is None:
        return [default] * length
    if len(value) != length:
        raise ValueError(
            f"stats {key!r} has {len(value)} entries, expected {length}"
        )
    return [float(item) for item in value]


_LAYER_NORM_ENV = "PHYSICSNEMO_FORCE_TE"


def _layer_norm_backend(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Report which LayerNorm provider physicsnemo will pick for this build.

    ``get_layer_norm_class()`` chooses Transformer Engine when CUDA is
    *visible*, not when the tensors live on CUDA (physicsnemo
    nn/module/layer_norm.py).  On a CUDA machine building a CPU model, TE's
    fuser then launches a CUDA kernel on CPU tensors and crashes with
    "CUDAGuardImpl initialized with non-CUDA DeviceType: cpu".
    ``PHYSICSNEMO_FORCE_TE=0`` is the documented override, read on every
    call, so it only needs to be set while the operator is constructed.
    """
    cuda = torch.cuda.is_available()
    device = str(kwargs.get("device") or "auto").strip().lower()
    on_cpu = device == "cpu" or (device == "auto" and not cuda)
    info: dict[str, Any] = {
        "layer_norm_backend": "te" if cuda else "torch",
    }
    if on_cpu and cuda:
        info.update(layer_norm_backend="torch", cpu_te_layernorm_bypassed=True)
    return info


class _MgnOperator(torch.nn.Module):
    """Normalizes physical inputs, builds the k-NN graph and rescales outputs."""

    coords_mean: torch.Tensor
    coords_std: torch.Tensor
    params_mean: torch.Tensor
    params_std: torch.Tensor
    target_rms: torch.Tensor
    layer_norm_backend: dict[str, Any]

    def __init__(
        self,
        inner: Any,
        stats: dict[str, Any],
        n_time: int,
        n_channels: int,
        params_dim: int | None = None,
        k_neighbors: int = DEFAULTS["k_neighbors"],
    ) -> None:
        super().__init__()
        self.inner = inner
        self.layer_norm_backend: dict[str, Any] = {}
        self.n_time = int(n_time)
        self.n_channels = int(n_channels)
        self.k_neighbors = max(1, int(k_neighbors))
        params_dim = int(params_dim or len(stats.get("params_mean") or []))
        if params_dim < 1:
            raise ValueError(
                "builder_kwargs must provide _params_dim or params_mean"
            )
        self.params_dim = params_dim
        for key, length, default in (
            ("coords_mean", 3, 0.0),
            ("coords_std", 3, 1.0),
            ("params_mean", params_dim, 0.0),
            ("params_std", params_dim, 1.0),
            ("target_rms", self.n_channels, 1.0),
        ):
            self.register_buffer(
                key,
                torch.tensor(
                    _vector(stats, key, length, default), dtype=torch.float32
                ),
                persistent=False,
            )
        # (n_points, device, graph, edge_features); rebuilt when either key
        # changes, e.g. after model.to(device) or with the example_input.
        self._graph_cache: tuple[Any, ...] | None = None

    def _graph(self, coords_norm: torch.Tensor) -> tuple[Any, Any]:
        key = (int(coords_norm.shape[0]), str(coords_norm.device))
        if self._graph_cache is not None and self._graph_cache[:2] == key:
            return self._graph_cache[2], self._graph_cache[3]
        from torch_geometric.data import Data  # noqa: PLC0415

        points = coords_norm.detach().cpu().numpy()
        edge_index_np = _knn_edges(points, self.k_neighbors)
        edge_index = torch.as_tensor(
            edge_index_np, dtype=torch.long, device=coords_norm.device
        )
        edge_features = torch.as_tensor(
            _edge_features(points, edge_index_np),
            dtype=torch.float32, device=coords_norm.device,
        )
        graph = Data(edge_index=edge_index, num_nodes=int(coords_norm.shape[0]))
        self._graph_cache = (*key, graph, edge_features)
        return graph, edge_features

    def forward(self, coords: Any, params: Any) -> Any:
        coords = torch.as_tensor(coords, dtype=torch.float32)
        params = torch.as_tensor(params, dtype=torch.float32)
        coords_norm = (coords - self.coords_mean) / self.coords_std
        params_norm = (params - self.params_mean) / self.params_std
        graph, edge_features = self._graph(coords_norm)
        node_features = torch.cat(
            [
                coords_norm,
                params_norm.reshape(1, -1).expand(coords_norm.shape[0], -1),
            ],
            dim=1,
        )
        out = self.inner(node_features, edge_features, graph)
        out = out.reshape(coords_norm.shape[0], self.n_time, self.n_channels)
        physical = out * self.target_rms
        return physical[:, 0, :] if self.n_time == 1 else physical


def build_model(**kwargs: Any) -> "_MgnOperator":
    """Package-side factory used by import_neural_operator.py."""
    stat_keys = (
        "coords_mean", "coords_std", "params_mean", "params_std", "target_rms",
    )
    stats = kwargs.get("_stats") or {
        key: kwargs[key] for key in stat_keys if key in kwargs
    }
    n_time = int(kwargs.get("_n_time", 1))
    n_channels = int(kwargs.get("_n_channels", 1))
    params_dim = int(
        kwargs.get("_params_dim") or len(stats.get("params_mean") or [])
    )
    if params_dim < 1:
        raise ValueError("builder_kwargs must provide _params_dim or _stats")
    info = _layer_norm_backend(kwargs)
    previous = os.environ.get(_LAYER_NORM_ENV)
    bypass = bool(info.get("cpu_te_layernorm_bypassed"))
    if bypass:
        os.environ[_LAYER_NORM_ENV] = "0"
    try:
        inner = _build_inner(kwargs, params_dim, n_time, n_channels)
    finally:
        if bypass:
            if previous is None:
                os.environ.pop(_LAYER_NORM_ENV, None)
            else:
                os.environ[_LAYER_NORM_ENV] = previous
    operator = _MgnOperator(
        inner, stats, n_time, n_channels, params_dim,
        int(kwargs.get("k_neighbors", DEFAULTS["k_neighbors"])),
    )
    operator.layer_norm_backend = info
    return operator


def _device(config: dict) -> str:
    name = str(_cfg(config, "device") or "auto").strip().lower()
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def _train_sample(model, coords, params, target, optimizer, grad_clip: float) -> float:
    model.train()
    optimizer.zero_grad()
    pred = model(coords, params)
    if pred.dim() == 2:
        pred = pred.unsqueeze(1)
    pred_normalized = pred / model.target_rms
    target_normalized = target / model.target_rms
    loss = torch.mean((pred_normalized - target_normalized) ** 2)
    loss.backward()
    if grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return float(loss.detach().cpu())


def _evaluate(
    model,
    coords,
    params,
    targets,
    indices: list[int],
) -> tuple[Any, Any, float]:
    model.eval()
    rms_values = []
    rel_values = []
    max_abs = 0.0
    with torch.no_grad():
        for index in indices:
            pred = model(coords, params[index])
            if pred.dim() == 2:
                pred = pred.unsqueeze(1)
            target = targets[index]
            diff = pred - target
            rms = torch.sqrt(diff.pow(2).mean(dim=(0, 1)))
            base = torch.sqrt(target.pow(2).mean(dim=(0, 1))).clamp_min(1e-12)
            rms_values.append(rms)
            rel_values.append(rms / base)
            max_abs = max(max_abs, float(diff.abs().max().cpu()))
    if not rms_values:
        zeros = torch.zeros(model.n_channels)
        return zeros, zeros, 0.0
    return (
        torch.stack(rms_values).mean(dim=0),
        torch.stack(rel_values).mean(dim=0),
        max_abs,
    )


_HYPER_KEYS = (
    "message_passing_steps",
    "n_hidden",
    "n_layers",
    "k_neighbors",
)


def run(config: dict) -> None:
    """Training entrypoint; writes the Route D delivery contract."""
    job = Path(
        config.get("job_dir") or Path(str(config["data_dir"])).resolve().parent
    )
    job.mkdir(parents=True, exist_ok=True)
    seed = _int(config, "seed")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    dataset = _load_dataset(config)
    coords_np = dataset["coords"]
    params_np = dataset["params"]
    targets_np = dataset["targets"]
    n_samples, n_points = params_np.shape[0], coords_np.shape[0]
    n_time, n_channels = int(targets_np.shape[2]), int(targets_np.shape[3])
    if n_samples < 1:
        raise ValueError("dataset has no samples")
    train_idx, val_idx = _split(
        n_samples, _float(config, "val_fraction"), seed
    )
    stats = _stats(
        coords_np, params_np, targets_np, train_idx,
        _int(config, "stats_samples"),
    )
    hyper = {key: _cfg(config, key) for key in _HYPER_KEYS}
    device = _device(config)
    model = build_model(
        _stats=stats,
        _n_time=n_time,
        _n_channels=n_channels,
        _params_dim=int(params_np.shape[1]),
        device=device,
        **hyper,
    )
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=_float(config, "lr"),
        weight_decay=_float(config, "weight_decay"),
    )
    coords = torch.as_tensor(coords_np, dtype=torch.float32, device=device)
    params_t = torch.as_tensor(params_np, dtype=torch.float32, device=device)
    targets_t = torch.as_tensor(targets_np, dtype=torch.float32, device=device)
    epochs = _int(config, "epochs")
    grad_clip = _float(config, "grad_clip")
    history: list[dict[str, Any]] = []
    started = time.time()
    _json(job / "progress.json", {
        "epoch": 0, "epochs": epochs, "epoch_time_s": None,
        "elapsed_s": 0.0, "loss": None, "val_loss": None,
    })
    for epoch in range(epochs):
        epoch_started = time.time()
        order = list(train_idx)
        random.Random(seed + epoch).shuffle(order)
        losses: list[float] = []
        for index in order:
            losses.append(_train_sample(
                model, coords, params_t[index], targets_t[index],
                optimizer, grad_clip,
            ))
        val_loss: float | None = None
        if val_idx:
            model.eval()
            with torch.no_grad():
                val_terms = []
                for index in val_idx:
                    pred = model(coords, params_t[index])
                    if pred.dim() == 2:
                        pred = pred.unsqueeze(1)
                    val_terms.append(float(torch.mean((
                        pred / model.target_rms
                        - targets_t[index] / model.target_rms
                    ) ** 2).cpu()))
                val_loss = float(np.mean(val_terms))
        epoch_time = time.time() - epoch_started
        elapsed = time.time() - started
        entry = {
            "epoch": epoch + 1,
            "loss": round(float(np.mean(losses)), 8) if losses else None,
            "val_loss": round(val_loss, 8) if val_loss is not None else None,
            "epoch_time_s": round(epoch_time, 3),
            "elapsed_s": round(elapsed, 1),
        }
        history.append(entry)
        _json(job / "progress.json", {
            "epoch": epoch + 1, "epochs": epochs,
            "epoch_time_s": entry["epoch_time_s"],
            "elapsed_s": entry["elapsed_s"],
            "loss": entry["loss"], "val_loss": entry["val_loss"],
        })

    rms, rel, max_abs = _evaluate(model, coords, params_t, targets_t, val_idx)
    rel_np = rel.detach().cpu().numpy()
    rms_np = rms.detach().cpu().numpy()
    threshold = _float(config, "deployable_rel_rmse")
    finite = bool(np.all(np.isfinite(rel_np)) and np.all(np.isfinite(rms_np)))
    max_rel = float(np.max(rel_np)) if rel_np.size else float("inf")
    mean_rel = float(np.mean(rel_np)) if rel_np.size else float("inf")
    deployable = bool(finite and max_rel < threshold)
    parameter_count = int(sum(item.numel() for item in model.parameters()))
    operator_name = type(model.inner).__name__
    per_channel = {
        name: {
            "rmse": float(rms_np[index]) if index < len(rms_np) else None,
            "rel_rmse": float(rel_np[index]) if index < len(rel_np) else None,
        }
        for index, name in enumerate(dataset["channels"])
    }
    last_epoch_time = history[-1]["epoch_time_s"] if history else None
    metrics = {
        "deployable": deployable,
        "max_rel_l2": max_rel,
        "mean_rel_l2": mean_rel,
        "max_abs": max_abs,
        "threshold": threshold,
        "per_channel": per_channel,
        "history": history,
        "runtime": {"device": device, **model.layer_norm_backend},
        "training": {
            "epochs": epochs,
            "epoch_time_s": last_epoch_time,
            "parameter_count": parameter_count,
            "operator": operator_name,
            "operator_family": "meshgraphnet",
            "device": device,
            "samples": n_samples,
            "train_samples": len(train_idx),
            "validation_samples": len(val_idx),
        },
        "validation": {
            "max_rel_l2": max_rel,
            "mean_rel_l2": mean_rel,
            "max_abs": max_abs,
        },
    }
    state = {
        key: value.detach().cpu()
        for key, value in model.state_dict().items()
    }
    torch.save(state, job / "checkpoint.pt")
    torch.save(stats, job / "data_stats.pt")
    builder_kwargs: dict[str, Any] = dict(stats)
    builder_kwargs.update({
        "_n_time": n_time,
        "_n_channels": n_channels,
        "_params_dim": int(params_np.shape[1]),
        "device": device,
        **{key: hyper[key] for key in _HYPER_KEYS},
    })
    architecture = {
        "schema_version": "1.0",
        "architecture": "mgn",
        "operator": operator_name,
        "operator_family": "meshgraphnet",
        "builder": "entry_mgn:build_model",
        "builder_file": "entry_mgn.py",
        "builder_kwargs": builder_kwargs,
        "input_schema": {
            "coords": {"shape": [-1, 3], "dtype": "float32"},
            "params": {"shape": [int(params_np.shape[1])], "dtype": "float32"},
        },
        "output_schema": {
            "fields": {"shape": [n_time, n_channels], "dtype": "float32"}
        },
        "input_ranges": {
            "coords": [
                [float(low), float(high)]
                for low, high in zip(coords_np.min(axis=0), coords_np.max(axis=0))
            ],
            "params": [
                [float(low), float(high)]
                for low, high in zip(params_np.min(axis=0), params_np.max(axis=0))
            ],
        },
        "example_input": {
            "coords": coords_np[: min(256, n_points)].tolist(),
            "params": params_np.mean(axis=0).tolist(),
        },
        "graph": {
            "construction": "knn",
            "k_neighbors": int(hyper.get("k_neighbors", DEFAULTS["k_neighbors"])),
            "edge_features": ["dx", "dy", "dz", "distance"],
            "symmetric": True,
        },
    }
    _json(job / "architecture.json", architecture)
    _json(job / "metrics.json", metrics)
    _json(job / "global_features.json", {
        "params": dataset["params_names"],
        "ignored_param_keys": dataset.get("ignored_param_keys", []),
        "channels": dataset["channels"],
        "time_values": [float(step) for step in dataset.get("time_values") or []],
        "n_points": n_points,
        "n_time": n_time,
    })
    _json(job / "compose_overrides.json", {
        "architecture": "mgn",
        "epochs": epochs,
        "threshold": threshold,
        "deployable": deployable,
    })
    print(
        f"mgn: {n_samples} samples, {n_points} points, "
        f"{n_channels} channels, {n_time} step(s), "
        f"k={int(hyper.get('k_neighbors', DEFAULTS['k_neighbors']))}"
    )
    print(
        f"validation: max relRMSE {max_rel:.3e}, mean {mean_rel:.3e}, "
        f"max abs {max_abs:.3e}; deployable={deployable} "
        f"(threshold {threshold:g})"
    )
    print(f"parameters: {parameter_count}; device: {device}")
    if not deployable:
        print(
            "WARNING: validation error is above the deployability threshold; "
            "train longer or revise the architecture before deployment."
        )


def main(config: dict) -> None:
    """Alias used by train.py when the entrypoint exposes main(config)."""
    run(config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    run(_read_json(Path(args.config).expanduser()))
