"""Import a Route D training job into a portable ``neural_operator`` package.

This script runs in its own process so the MCP server never imports torch.
The job contract written by ``scaffold_training`` / ``train.py`` is:

  checkpoint.pt      torch state_dict for the declared architecture
  architecture.json  {architecture, builder: "module:factory", builder_kwargs,
                      input_schema, output_schema, input_ranges?, example_input?,
                      builder_file?}
  metrics.json       free-form validation metrics; may set "deployable": false
  result.json        written by train.py (completed / not_deployable / error)
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import re
import shutil
import site
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from .result_contract import write_result
except ImportError:
    from result_contract import write_result  # type: ignore[no-redef]

SCHEMA_VERSION = "1.0"
_RUNTIME_FILES = ("load_model.py", "predict.py")
_BASE_REQUIREMENTS = ("torch>=2.0", "numpy>=1.24")
_EXCLUDED_TOP_LEVELS = frozenset({"cae_surrogate_advisor"})
_REQUIREMENT_NAME = re.compile(r"^[A-Za-z0-9._-]+")
_DOTTED_MODULE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)+$")
_REQUIREMENT_SOURCE_NOTES = {
    "static_imports": (
        "top-level modules imported by the shipped runtime files "
        "(builder.py, load_model.py, predict.py), reduced to roots and "
        "excluding torch's declared dependencies"
    ),
    "observed_imports": (
        "top-level modules imported while building and smoke-testing the "
        "model, reduced to roots (a distribution another listed "
        "distribution requires is not repeated) and excluding torch's "
        "dependency closure including extras"
    ),
    "template_declared": (
        "distributions the training template declares in its top-level "
        "``extra_runtime_requirements`` list because they are imported "
        "inside the operator library (for example torch-scatter inside "
        "MeshGraphNet) and therefore never show up in an import scan; "
        "version_tested is null when the export machine lacks the package"
    ),
}


class MissingTorchError(ImportError):
    """Raised when the importer subprocess cannot import torch."""


def _import_torch():
    try:
        import torch  # noqa: PLC0415
    except ImportError as exc:
        raise MissingTorchError(
            "torch is required to verify a Route D checkpoint; "
            "install it with 'pip install torch'"
        ) from exc
    return torch


def _read_json(path: Path, label: str) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        raise ValueError(f"cannot read {label}: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} root must be an object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _finite(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_finite(value), indent=2, allow_nan=False), encoding="utf8"
    )


def _names(schema: Any) -> list[str]:
    if isinstance(schema, dict):
        return [str(name) for name in schema]
    if isinstance(schema, list):
        return [str(name) for name in schema]
    return []


def _resolve_builder(arch: dict, job_dir: Path) -> tuple[str, str, Path | None]:
    builder = str(arch.get("builder", "")).strip()
    if ":" not in builder:
        raise ValueError("architecture.json must set builder to 'module:factory'")
    module_name, factory_name = builder.split(":", 1)
    if not module_name or not factory_name:
        raise ValueError(f"invalid builder {builder!r}; expected 'module:factory'")
    builder_file = arch.get("builder_file")
    if not builder_file:
        return module_name, factory_name, None
    source = Path(str(builder_file)).expanduser()
    if not source.is_absolute():
        source = job_dir / source
    if not source.is_file():
        raise ValueError(f"builder_file not found: {source}")
    return module_name, factory_name, source


def _build_model(arch: dict, job_dir: Path):
    torch = _import_torch()
    module_name, factory_name, builder_file = _resolve_builder(arch, job_dir)
    if builder_file is not None:
        if str(builder_file.parent) not in sys.path:
            sys.path.insert(0, str(builder_file.parent))
        spec = importlib.util.spec_from_file_location(module_name, builder_file)
        if spec is None or spec.loader is None:
            raise ValueError(f"cannot load builder_file: {builder_file}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        if str(job_dir) not in sys.path:
            sys.path.insert(0, str(job_dir))
        module = importlib.import_module(module_name)
    factory = getattr(module, factory_name, None)
    if factory is None:
        raise ValueError(f"builder factory not found: {module_name}:{factory_name}")
    kwargs = arch.get("builder_kwargs") or {}
    if not isinstance(kwargs, dict):
        raise ValueError("architecture.json builder_kwargs must be an object")
    kwargs = dict(kwargs)
    if "device" in kwargs:
        # The importer runs a CPU forward smoke test and exports ONNX, so a
        # package trained on CUDA has to rebuild its operator on CPU as well.
        kwargs["device"] = "cpu"
    model = factory(**kwargs)
    return torch, model, module_name, factory_name, builder_file


def _load_checkpoint(torch, path: Path) -> dict:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"checkpoint.pt is missing or empty: {path}")
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # torch < 1.13 has no weights_only argument
        state = torch.load(path, map_location="cpu")
    if not isinstance(state, dict) or not state:
        raise ValueError("checkpoint.pt must contain a non-empty state_dict")
    bad_keys = [key for key in state if not isinstance(key, str)]
    if bad_keys:
        raise ValueError(
            f"checkpoint state_dict keys must be strings; got {bad_keys[:4]}"
        )
    return state


def _load_state(model, state: dict) -> None:
    try:
        result = model.load_state_dict(state, strict=False)
    except RuntimeError as exc:
        raise ValueError(f"checkpoint does not match the architecture: {exc}") from exc
    if result.missing_keys or result.unexpected_keys:
        raise ValueError(
            "checkpoint does not match the architecture: missing keys "
            f"{result.missing_keys[:8]}; unexpected keys "
            f"{result.unexpected_keys[:8]}"
        )


def _tensor(torch, name: str, spec: Any, value: Any):
    if not isinstance(spec, dict):
        return torch.as_tensor(value)
    dtype_name = str(spec.get("dtype", "float32"))
    dtype = {
        "float32": torch.float32,
        "float64": torch.float64,
        "int64": torch.int64,
        "int32": torch.int32,
        "bool": torch.bool,
    }.get(dtype_name)
    if dtype is None:
        raise ValueError(f"input {name!r} has unsupported dtype {dtype_name!r}")
    tensor = torch.as_tensor(value, dtype=dtype)
    shape = spec.get("shape")
    if shape:
        dims = [int(item) for item in shape]
        if -1 in dims:
            fixed = math.prod(item for item in dims if item != -1) or 1
            if fixed <= 0 or tensor.numel() % fixed != 0:
                raise ValueError(
                    f"input {name!r} has {tensor.numel()} values, which does "
                    f"not fit shape {dims}"
                )
            resolved = list(dims)
            resolved[resolved.index(-1)] = tensor.numel() // fixed
            tensor = tensor.reshape(resolved)
        elif tensor.numel() == math.prod(dims):
            tensor = tensor.reshape(dims)
    return tensor


def _all_finite(value: Any) -> bool:
    torch = _import_torch()
    if isinstance(value, torch.Tensor):
        if value.is_floating_point() or value.is_complex():
            return bool(torch.isfinite(value).all())
        return True
    if isinstance(value, dict):
        return all(_all_finite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_all_finite(item) for item in value)
    return True


def _describe(value: Any) -> Any:
    torch = _import_torch()
    if isinstance(value, torch.Tensor):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, dict):
        return {str(key): _describe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_describe(item) for item in value]
    return {"type": type(value).__name__}


def _checkpoint_dtype(torch, state: dict) -> str | None:
    for value in state.values():
        if isinstance(value, torch.Tensor):
            return str(value.dtype).replace("torch.", "")
    return None


def _forward_smoke(torch, model, arch: dict) -> dict:
    example = arch.get("example_input")
    if not isinstance(example, dict) or not example:
        return {
            "status": "skipped",
            "reason": "architecture.json has no example_input",
        }
    schema = arch.get("input_schema") or {}
    tensors: dict[str, Any] = {}
    for name, spec in (schema.items() if isinstance(schema, dict) else []):
        if name not in example:
            return {
                "status": "skipped",
                "reason": f"example_input is missing {name!r}",
            }
        tensors[name] = _tensor(torch, str(name), spec, example[name])
    model.eval()
    with torch.no_grad():
        try:
            raw = model(**tensors)
        except TypeError:
            raw = model(*tensors.values())
    if not _all_finite(raw):
        raise ValueError("forward smoke produced non-finite outputs")
    return {"status": "ok", "outputs": _describe(raw)}


def _requirement_source_note(source: str) -> str:
    # One segment per ``+``-separated part of ``source``, each prefixed with
    # the part it explains so the note can be matched against ``source``.
    notes = [
        f"{part}: {_REQUIREMENT_SOURCE_NOTES[part]}"
        for part in source.split("+")
        if _REQUIREMENT_SOURCE_NOTES.get(part)
    ]
    return " + ".join(notes)


def _normalized_requirement(name: str) -> str:
    match = _REQUIREMENT_NAME.match(name.strip())
    return (match.group(0) if match else name.strip()).lower().replace("_", "-")


_RE_VERSION_BOUND = re.compile(r"[<>=!~]")


def _constrained_spec(spec: str) -> bool:
    """True when a requirement carries a version bound (``a<2``, ``b>=1``)."""
    return bool(_RE_VERSION_BOUND.search(spec))


def _requires_names(distribution: str, include_extras: bool = False) -> set[str]:
    try:
        requires = importlib.metadata.requires(distribution) or []
    except importlib.metadata.PackageNotFoundError:
        return set()
    return {
        _normalized_requirement(item)
        for item in requires
        if include_extras or ("extra ==" not in item and "extra==" not in item)
    }


def _dependency_closure(
    distributions: set[str], include_extras: bool = False
) -> set[str]:
    """Installed distributions reachable from ``distributions``.

    ``include_extras=True`` also follows ``extra ==`` edges. torch imports
    ``astunparse`` and ``dill`` unconditionally although its metadata lists
    them as extras, so pruning against the strict closure made them look
    like independent runtime dependencies.
    """
    seen: set[str] = set()
    pending = list(distributions)
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        pending.extend(_requires_names(current, include_extras) - seen)
    return seen - distributions


def _static_import_roots(files: tuple[Path, ...]) -> set[str]:
    """Top-level modules named by imports in the shipped runtime sources."""
    roots: set[str] = set()
    for item in files:
        path = Path(item)
        if not path.is_file():
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        except (OSError, SyntaxError, ValueError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    roots.add(alias.name.split(".", 1)[0])
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    roots.add(node.module.split(".", 1)[0])
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                # Templates resolve optional backends through
                # importlib.import_module over a tuple of dotted names.
                candidate = node.value.strip()
                if _DOTTED_MODULE.match(candidate):
                    roots.add(candidate.split(".", 1)[0])
    return roots


def _importable_by_name(name: str) -> bool:
    """True when a plain ``import name`` can locate the module."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ValueError, ImportError):
        return False  # virtual or compile-time module without a spec


def _template_declared_requirements(builder_file: Path | None) -> list[str]:
    """``extra_runtime_requirements`` from the builder source, read with AST.

    The builder is the training template copied into the job; the assignment
    must be a literal list/tuple of strings at module level.  Anything else is
    ignored so a template cannot make the exporter execute code here."""
    if builder_file is None or not Path(builder_file).is_file():
        return []
    try:
        tree = ast.parse(
            Path(builder_file).read_text(encoding="utf-8-sig"), filename=str(builder_file)
        )
    except (OSError, SyntaxError, ValueError):
        return []
    for node in tree.body:
        targets: list[ast.expr]
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
            value = node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
            value = node.value
        else:
            continue
        if not any(isinstance(item, ast.Name) and item.id == "extra_runtime_requirements"
                   for item in targets):
            continue
        if not isinstance(value, (ast.List, ast.Tuple)):
            return []
        specs: list[str] = []
        for element in value.elts:
            if isinstance(element, ast.Constant) and isinstance(element.value, str):
                specs.append(element.value.strip())
        return [item for item in specs if item]
    return []


def _runtime_requirements(
    before: set[str],
    local_dirs: tuple[Path, ...] = (),
    static_files: tuple[Path, ...] = (),
    declared: tuple[str, ...] = (),
) -> dict:
    """Root third-party distributions the portable package needs beyond torch.

    ``static_imports`` scans the shipped runtime sources and wins when it
    finds anything: it sees imports that ``sys.modules`` misses (a template
    that resolves ``physicsnemo`` through ``importlib.import_module``) and
    ignores everything torch pulled in while the builder ran. Otherwise the
    observed ``sys.modules`` diff is used, pruned with torch's dependency
    closure *including* extras edges so extras-only dependencies such as
    ``astunparse`` and ``dill`` do not surface as roots.

    The portable package must declare everything the checkpoint needs at
    inference time (for example ``physicsnemo`` for the GeoTransolver
    template). Only roots are kept: a distribution that another listed
    distribution already requires is installed with it.

    ``packages_distributions`` can map one import name to several
    distributions: ``physicsnemo`` is shipped by both ``nvidia-physicsnemo``
    and its add-on ``nvidia-physicsnemo.sym``, which requires the base
    package.  Registering both made the root pruning below drop the base
    package (it is a dependency of the add-on) and leave only the add-on in
    ``requirements.txt``.  When a module resolves to several candidates the
    ones that another candidate requires are kept and the rest dropped; the
    decision is recorded in ``ambiguous_distributions``.  Candidates with no
    such dependency among them are all kept.

    ``declared`` are distributions the template names in
    ``extra_runtime_requirements``; they are added when an import scan cannot
    see them and marked ``declared`` in the package record.
    A declared spec with a version bound also replaces the bare name an
    import scan found for the same distribution and is never pruned as a
    dependency of another listed distribution: the bound is an API
    constraint (``warp-lang<1.13`` for PhysicsNeMo 2.0), not whatever the
    parent distribution happens to require today.
    """
    top_levels = {module.split(".", 1)[0] for module in set(sys.modules) - before}
    observed = sorted(
        name for name in top_levels
        if name and not name.startswith("_")
        and name not in sys.stdlib_module_names
        and name not in _EXCLUDED_TOP_LEVELS
    )
    static = _static_import_roots(static_files)
    static_names = [name for name in observed if name in static]
    if static_names:
        names = static_names
        excluded = _dependency_closure({"torch"}) | {"torch", "numpy"}
        source = "static_imports"
    else:
        names = observed
        excluded = _dependency_closure(
            {"torch"}, include_extras=True
        ) | {"torch", "numpy"}
        source = "observed_imports"
    try:
        mapping = importlib.metadata.packages_distributions()
    except Exception:  # noqa: BLE001 - broken site-packages metadata must not block export
        mapping = {}
    roots: dict[str, dict] = {}
    unresolved: list[str] = []
    ambiguous: list[dict] = []
    site_dirs = [
        Path(item).resolve()
        for item in [*site.getsitepackages(), site.getusersitepackages()]
        if item
    ]
    for name in names:
        module_file = getattr(sys.modules.get(name), "__file__", None)
        if module_file and any(
            Path(module_file).resolve().is_relative_to(local.resolve())
            for local in local_dirs
        ):
            continue  # shipped inside the package (builder.py), not a pip dependency
        resolved = sorted(set(mapping.get(name) or []))
        if resolved and all(
            _normalized_requirement(item) in excluded for item in resolved
        ):
            continue  # already provided by the base requirements
        distributions = [
            item for item in resolved
            if _normalized_requirement(item) not in excluded
        ]
        if len(distributions) > 1:
            keys = {item: _normalized_requirement(item) for item in distributions}
            base = [
                item for item in distributions
                if any(
                    keys[item] in _requires_names(other)
                    for other in distributions if other != item
                )
            ]
            if base:
                dropped = [item for item in distributions if item not in base]
                ambiguous.append({
                    "module": name,
                    "candidates": sorted(distributions),
                    "chosen": sorted(base),
                    "dropped": sorted(dropped),
                    "reason": (
                        "dropped candidates require a kept candidate, so the kept "
                        "one is the base distribution to install"
                    ),
                })
                distributions = base
        if not distributions:
            # A module inside site-packages without its own distribution is
            # bundled in another installed package, and a module that is not
            # importable by name is a compile-time artifact; nothing to install.
            if (not module_file or not any(
                Path(module_file).resolve().is_relative_to(folder)
                for folder in site_dirs
            )) and _importable_by_name(name):
                unresolved.append(name)
            continue
        for distribution in distributions:
            key = _normalized_requirement(distribution)
            if key in roots:
                continue
            try:
                version: str | None = importlib.metadata.version(distribution)
            except importlib.metadata.PackageNotFoundError:
                version = None
            roots[key] = {
                "module": name,
                "distribution": distribution,
                "version_tested": version,
            }
    declared_keys: list[str] = []
    for spec in declared:
        text = str(spec).strip()
        key = _normalized_requirement(text)
        if not key or key in excluded:
            continue
        if key in roots:
            # The scan saw this distribution but only knows its installed
            # name; a bound in the declaration is information the scan cannot
            # infer, so the declaration replaces the name.
            if _constrained_spec(text):
                roots[key]["distribution"] = text
                roots[key]["declared"] = True
                declared_keys.append(key)
            continue
        try:
            version = importlib.metadata.version(key)
        except importlib.metadata.PackageNotFoundError:
            version = None
        roots[key] = {
            "module": None,
            "distribution": text,
            "version_tested": version,
            "declared": True,
        }
        declared_keys.append(key)
    if declared_keys:
        source = f"{source}+template_declared"
    closures = {key: _dependency_closure({key}) for key in roots}
    constrained = {
        key for key, item in roots.items()
        if item.get("declared") and _constrained_spec(str(item.get("distribution", "")))
    }
    packages = [
        roots[key] for key in sorted(roots)
        if key in constrained
        or not any(key in closures[other] for other in roots if other != key)
    ]
    if not packages:
        packages = [roots[key] for key in sorted(roots)]
    return {
        "packages": packages,
        "unresolved_modules": sorted(unresolved),
        "ambiguous_distributions": ambiguous,
        "source": source,
    }


def _requirement_specs(packages: list[dict]) -> list[str]:
    # No version floor: the exporter runs on the training machine, so its
    # installed versions are not a valid lower bound for the runtime image.
    # The tested version is recorded as ``version_tested`` in the manifest.
    # A bound a template declares (``warp-lang<1.13``) is kept verbatim: it
    # encodes an API constraint, not the training machine's version.
    return [
        str(item["distribution"])
        for item in packages
        if item.get("distribution")
    ]


def _requirements_text(packages: list[dict]) -> str:
    return "\n".join(list(_BASE_REQUIREMENTS) + _requirement_specs(packages)) + "\n"


def _write_inference(package_dir: Path, requirements: list[dict]) -> None:
    inference = package_dir / "inference"
    inference.mkdir(parents=True, exist_ok=True)
    source_dir = Path(__file__).with_name("neural_operator_inference")
    for name in _RUNTIME_FILES:
        shutil.copyfile(source_dir / name, inference / name)
    (inference / "requirements.txt").write_text(
        _requirements_text(requirements), encoding="utf8"
    )


def _write_metadata(
    package_dir: Path,
    job_dir: Path,
    config: dict,
    arch: dict,
    selected: dict,
    metrics: dict,
    result: dict,
    exports: dict,
    runtime_requirements: dict,
) -> None:
    metadata = package_dir / "metadata"
    metadata.mkdir(parents=True, exist_ok=True)
    inputs = _names(arch.get("input_schema")) or _names(arch.get("input_names"))
    outputs = _names(arch.get("output_schema")) or _names(arch.get("output_names"))
    _json(metadata / "inputs.json", {"names": inputs})
    _json(metadata / "outputs.json", {"names": outputs})
    units_value = arch.get("units")
    units = units_value if isinstance(units_value, dict) else {}
    ports = {
        "inputs": [
            {
                "name": name,
                "range": (arch.get("input_ranges") or {}).get(name),
                "unit": units.get(name),
            }
            for name in inputs
        ],
        "outputs": [{"name": name, "unit": units.get(name)} for name in outputs],
    }
    _json(metadata / "ports_and_units.json", ports)
    _json(metadata / "training_config.json", {
        "route": "D",
        "architecture": arch.get("architecture", "custom"),
        "data_dir": config.get("data_dir"),
        "entrypoint": config.get("entrypoint"),
        "params": config.get("params") or {},
        "result_status": result.get("status"),
        "metrics": _finite(metrics),
    })
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "package_role": "surrogate_model_package",
        "not_included": [
            "live data ingestion", "state estimation", "online calibration",
            "drift monitoring", "digital twin runtime",
        ],
        "model_kind": "neural_operator",
        "model_detail": {
            "model_type": "neural_operator",
            "architecture": arch.get("architecture", "custom"),
            "format": ["pt", "json"],
        },
        "domain_guard": (
            {
                "policy": "clamp_and_flag",
                "input_ranges": arch.get("input_ranges") or {},
                "note": (
                    "inference/predict.py applies ood_policy='clamp' or 'error'; "
                    "always review applicability.status"
                ),
            }
            if arch.get("input_ranges")
            else {
                "policy": "not_enforced",
                "note": (
                    "no input_ranges in architecture.json; validate inputs "
                    "before deployment"
                ),
            }
        ),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_result": {
            "path": str(job_dir / "result.json"),
            "sha256": _sha256(job_dir / "result.json")
            if (job_dir / "result.json").is_file() else None,
        },
        "inference": {
            "entrypoint": "inference/predict.py",
            "runtime": "torch",
            "input_format": "JSON: {inputs:{name:[values]}, ood_policy?:\"clamp\"|\"error\"}",
            "output_format": "JSON",
            "runtime_requirements": {
                "source": runtime_requirements.get("source") or "observed_imports",
                "source_note": _requirement_source_note(
                    runtime_requirements.get("source") or "observed_imports"
                ),
                "packages": runtime_requirements.get("packages") or [],
                "unresolved_modules": runtime_requirements.get("unresolved_modules") or [],
                "unresolved_note": (
                    "imported top-level modules without their own distribution "
                    "and outside site-packages; expected to be only modules "
                    "shipped with this package"
                ),
                "ambiguous_distributions": runtime_requirements.get("ambiguous_distributions") or [],
                "ambiguous_note": (
                    "import names shipped by several installed distributions; only "
                    "the base distribution a candidate requires is listed in "
                    "packages (the add-on is installed with it)"
                ),
            },
        },
        "exports": exports,
    }
    _json(metadata / "manifest.json", manifest)
    validation = package_dir / "validation"
    validation.mkdir(parents=True, exist_ok=True)
    _json(validation / "metrics.json", {
        **_finite(metrics),
        "load_verified": selected.get("load_verified"),
        "forward_smoke": selected.get("forward_smoke"),
        "parameter_count": selected.get("parameter_count"),
    })
    reports = package_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    model_card = [
        "# Model Card", "",
        "- Model kind: `neural_operator`",
        f"- Architecture: `{arch.get('architecture', 'custom')}`",
        f"- Builder: `{selected.get('builder')}`",
        f"- Parameters: {selected.get('parameter_count')}",
        f"- Inputs: {', '.join(inputs) or 'not recorded'}",
        f"- Outputs: {', '.join(outputs) or 'not recorded'}",
        (
            "- Runtime requirements: "
            f"{', '.join(_requirement_specs(runtime_requirements.get('packages') or [])) or 'torch and numpy only'}"
        ),
        "- Intended use: offline surrogate inference from finished simulation data.",
        "- Out of scope: live data, state estimation, online calibration and drift monitoring.",
        "- Out-of-domain policy: check `applicability.status` on every prediction.",
    ]
    (reports / "model_card.md").write_text("\n".join(model_card) + "\n", encoding="utf8")
    validation_report = [
        "# Validation Report", "",
        f"- Checkpoint load: {'verified' if selected.get('load_verified') else 'failed'}",
        f"- Forward smoke: {json.dumps(selected.get('forward_smoke'))}",
        "- Metrics come from the training entrypoint's `metrics.json`.",
        "- The importer verifies loadability and schema, not physical accuracy.",
    ]
    (reports / "validation_report.md").write_text(
        "\n".join(validation_report) + "\n", encoding="utf8"
    )


def import_job(job_dir: Path, output_dir: Path) -> dict:
    job_dir = job_dir.expanduser().resolve()
    result_path = job_dir / "result.json"
    result = _read_json(result_path, "result.json") if result_path.is_file() else {}
    if result.get("status") not in (None, "completed", "not_deployable"):
        raise ValueError(
            f"training result status is {result.get('status')!r}; "
            "only completed/not_deployable jobs can be imported"
        )
    config_path = job_dir / "config.json"
    config = _read_json(config_path, "config.json") if config_path.is_file() else {}
    checkpoint = job_dir / "checkpoint.pt"
    arch_path = job_dir / "architecture.json"
    metrics_path = job_dir / "metrics.json"
    arch = _read_json(arch_path, "architecture.json")
    metrics = _read_json(metrics_path, "metrics.json")

    before_modules = set(sys.modules)
    try:
        torch, model, _module_name, factory_name, builder_file = _build_model(
            arch, job_dir
        )
    except MissingTorchError:
        raise
    except Exception as exc:  # noqa: BLE001 - preserve the training verdict
        if (
            result.get("status") == "not_deployable"
            or metrics.get("deployable") is False
        ):
            return {
                "status": "not_deployable",
                "model_type": "neural_operator",
                "architecture": arch.get("architecture", "custom"),
                "output_dir": str(output_dir.expanduser().resolve()),
                "load_verified": False,
                "builder_error": {
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                },
                "validation": _finite(metrics),
                "warning": (
                    "metrics.json marks the model not deployable and the "
                    "builder could not be loaded; no package was written"
                ),
            }
        raise
    state = _load_checkpoint(torch, checkpoint)
    _load_state(model, state)
    parameter_count = int(sum(parameter.numel() for parameter in model.parameters()))
    forward = _forward_smoke(torch, model, arch)
    inference_dir = Path(__file__).with_name("neural_operator_inference")
    static_files = tuple(
        path for path in (
            builder_file,
            inference_dir / "load_model.py",
            inference_dir / "predict.py",
        )
        if path is not None and Path(path).is_file()
    )
    runtime_requirements = _runtime_requirements(
        before_modules,
        (job_dir, Path(__file__).resolve().parent),
        static_files=static_files,
        declared=tuple(_template_declared_requirements(builder_file)),
    )
    exports = {
        "pt": {
            "status": "source",
            "path": "model/checkpoint.pt",
            "sha256": _sha256(checkpoint),
            "dtype": _checkpoint_dtype(torch, state),
            "validation": {
                "status": "reported",
                "max_rel_l2": metrics.get("max_rel_l2"),
                "note": (
                    "metrics reported by the training entrypoint; the "
                    "importer verifies checkpoint load and forward smoke"
                ),
            },
            "runtime": "torch",
        }
    }

    package_dir = output_dir.expanduser().resolve()
    model_dir = package_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(checkpoint, model_dir / "checkpoint.pt")
    normalized_arch = dict(arch)
    normalized_arch["schema_version"] = arch.get("schema_version", SCHEMA_VERSION)
    if builder_file is not None:
        shutil.copyfile(builder_file, model_dir / "builder.py")
        normalized_arch["builder_file"] = "builder.py"
        normalized_arch["builder"] = f"builder:{factory_name}"
    _json(model_dir / "architecture.json", normalized_arch)
    selected = {
        "model_type": "neural_operator",
        "architecture": arch.get("architecture", "custom"),
        "builder": normalized_arch["builder"],
        "builder_file": normalized_arch.get("builder_file"),
        "builder_kwargs": arch.get("builder_kwargs") or {},
        "checkpoint": "checkpoint.pt",
        "parameter_count": parameter_count,
        "input_schema": arch.get("input_schema") or {},
        "output_schema": arch.get("output_schema") or {},
        "input_ranges": arch.get("input_ranges") or {},
        "domain_guard": {
            "policy": "clamp_and_flag" if arch.get("input_ranges") else "not_enforced",
            "input_ranges": arch.get("input_ranges") or {},
        },
        "load_verified": True,
        "forward_smoke": forward,
        "usage": (
            "python inference/predict.py --package <package_dir> "
            "--request request.json --out response.json"
        ),
    }
    _json(model_dir / "selected_model.json", selected)
    _write_inference(package_dir, runtime_requirements["packages"])
    _write_metadata(
        package_dir, job_dir, config, normalized_arch, selected, metrics,
        result, exports, runtime_requirements,
    )
    status = "not_deployable" if metrics.get("deployable") is False else "ok"
    return {
        "status": status,
        "model_type": "neural_operator",
        "architecture": arch.get("architecture", "custom"),
        "output_dir": str(package_dir),
        "load_verified": True,
        "parameter_count": parameter_count,
        "forward_smoke": forward,
        "validation": _finite(metrics),
        "exports": exports,
        "builder": normalized_arch["builder"],
        "builder_file": bool(builder_file),
        "torch_version": str(torch.__version__),
        "runtime_requirements": _requirement_specs(runtime_requirements["packages"]),
        **({"warning": "metrics.json sets deployable=false"}
           if status == "not_deployable" else {}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    result: dict = {}
    try:
        result = import_job(args.job_dir, args.output_dir)
    except MissingTorchError as exc:
        result = {
            "status": "error",
            "error": str(exc),
            "missing_libraries": ["torch"],
            "install_commands": ["pip install torch"],
        }
    except Exception as exc:  # noqa: BLE001 - structured CLI boundary
        result = {
            "status": "error",
            "error": str(exc),
            "error_type": type(exc).__name__,
        }
    if args.json_out:
        write_result(args.json_out, result)
    print(json.dumps(_finite(result), allow_nan=False))
    if result.get("status") not in ("ok", "not_deployable"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
