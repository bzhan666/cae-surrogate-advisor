"""JSON inference for a packaged neural operator (torch runtime).

Usage:
    python predict.py --package <package_dir> --request req.json --out resp.json

Request:
    {"inputs": {"name": [[...]]}, "ood_policy": "clamp" | "error"}
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

try:
    from .load_model import load_model
except ImportError:
    from load_model import load_model  # type: ignore[no-redef]

_DTYPES = {
    "float32": torch.float32,
    "float64": torch.float64,
    "int64": torch.int64,
    "int32": torch.int32,
    "bool": torch.bool,
}


def _tensor(name: str, spec: dict, value: Any) -> torch.Tensor:
    dtype = _DTYPES.get(str(spec.get("dtype", "float32")))
    if dtype is None:
        raise ValueError(f"input {name!r} has unsupported dtype {spec.get('dtype')!r}")
    tensor = torch.as_tensor(value, dtype=dtype)
    shape = spec.get("shape")
    if shape:
        dims = [int(item) for item in shape]
        if -1 in dims:
            if any(item != -1 and item <= 0 for item in dims):
                raise ValueError(f"input {name!r} has invalid shape {dims}")
            fixed = math.prod(item for item in dims if item != -1) or 1
            if tensor.numel() % fixed != 0:
                raise ValueError(
                    f"input {name!r} has {tensor.numel()} values, which does not "
                    f"fit shape {dims}"
                )
            resolved = list(dims)
            resolved[resolved.index(-1)] = tensor.numel() // fixed
            tensor = tensor.reshape(resolved)
        else:
            if tensor.numel() != math.prod(dims):
                raise ValueError(
                    f"input {name!r} has {tensor.numel()} values, expected "
                    f"{math.prod(dims)} for shape {dims}"
                )
            tensor = tensor.reshape(dims)
    return tensor




def _cast_bound(tensor: torch.Tensor, value: Any) -> float:
    if tensor.is_floating_point():
        return float(torch.tensor(float(value), dtype=tensor.dtype))
    return float(value)


def _check_domain(
    tensors: dict[str, torch.Tensor], ranges: dict, policy: str
) -> tuple[dict[str, torch.Tensor], int]:
    """Flag inputs outside the exported ranges, clamping when allowed.

    Exported bounds are float64 extremes of the training data while the
    model consumes float32; rounding a bound through the tensor dtype keeps
    training points themselves inside the domain.
    """
    outside = 0
    clamped: dict[str, torch.Tensor] = {}
    for name, tensor in tensors.items():
        bounds = ranges.get(name)
        if not bounds:
            clamped[name] = tensor
            continue
        if isinstance(bounds[0], (list, tuple)):
            try:
                pairs = [(float(pair[0]), float(pair[1])) for pair in bounds]
            except (TypeError, ValueError, IndexError) as exc:
                raise ValueError(
                    f"input range for {name!r} must be [[min, max], ...]"
                ) from exc
            pairs = [
                (_cast_bound(tensor, low), _cast_bound(tensor, high))
                for low, high in pairs
            ]
            if tensor.shape[-1] != len(pairs):
                raise ValueError(
                    f"input {name!r} has {tensor.shape[-1]} components but "
                    f"{len(pairs)} ranges were exported"
                )
            lows = torch.tensor(
                [pair[0] for pair in pairs], dtype=torch.float64
            )
            highs = torch.tensor(
                [pair[1] for pair in pairs], dtype=torch.float64
            )
            values = tensor.detach().to(torch.float64)
            outside += int(((values < lows) | (values > highs)).sum())
            if tensor.is_floating_point():
                clamped[name] = torch.minimum(
                    torch.maximum(tensor, lows.to(tensor.dtype)),
                    highs.to(tensor.dtype),
                )
            else:
                clamped[name] = tensor
            continue
        try:
            low, high = float(bounds[0]), float(bounds[1])
        except (TypeError, ValueError, IndexError) as exc:
            raise ValueError(f"input range for {name!r} must be [min, max]") from exc
        low, high = _cast_bound(tensor, low), _cast_bound(tensor, high)
        values = tensor.detach().to(torch.float64)
        outside += int(((values < low) | (values > high)).sum())
        if tensor.is_floating_point():
            clamped[name] = torch.clamp(tensor, min=low, max=high)
        else:
            clamped[name] = tensor
    if outside and policy == "error":
        raise ValueError(
            f"{outside} input values fall outside the exported training ranges; "
            "pass ood_policy='clamp' to clamp and flag them"
        )
    return clamped, outside


def _to_json(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        array = value.detach().cpu()
        if array.is_floating_point() and not bool(torch.isfinite(array).all()):
            raise ValueError("model produced non-finite output values")
        return array.tolist()
    if isinstance(value, dict):
        return {str(key): _to_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json(item) for item in value]
    return value


def _named_outputs(raw: Any, names: list[str]) -> tuple[list[str], dict]:
    if isinstance(raw, dict):
        keys = [str(key) for key in raw]
        return keys, {str(key): _to_json(value) for key, value in raw.items()}
    if isinstance(raw, (list, tuple)):
        keys = names if len(names) == len(raw) else [f"output_{i}" for i in range(len(raw))]
        return keys, {key: _to_json(value) for key, value in zip(keys, raw)}
    keys = names[:1] or ["output"]
    return keys, {keys[0]: _to_json(raw)}


def _call_model(model: Any, tensors: dict[str, torch.Tensor]) -> Any:
    try:
        return model(**tensors)
    except TypeError:
        return model(*tensors.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True)
    parser.add_argument("--request", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    request_path = Path(args.request).expanduser()
    request = json.loads(request_path.read_text(encoding="utf-8-sig"))
    policy = str(request.get("ood_policy", "clamp")).lower()
    if policy not in ("clamp", "error"):
        raise SystemExit("ood_policy must be 'clamp' or 'error'")

    model, arch = load_model(args.package)
    schema = arch.get("input_schema") or {}
    if not isinstance(schema, dict):
        raise SystemExit("architecture.json input_schema must be an object")
    values = request.get("inputs") or {}
    if not isinstance(values, dict):
        raise SystemExit("request inputs must be an object")
    tensors = {
        name: _tensor(name, spec, values[name])
        for name, spec in schema.items()
        if name in values
    }
    missing = [name for name in schema if name not in values]
    if missing:
        raise SystemExit(f"request is missing inputs: {', '.join(missing)}")
    tensors, outside = _check_domain(
        tensors, arch.get("input_ranges") or {}, policy
    )
    with torch.no_grad():
        raw = _call_model(model, tensors)
    output_names, outputs = _named_outputs(raw, list((arch.get("output_schema") or {})))
    response = {
        "output_names": output_names,
        "outputs": outputs,
        "applicability": {
            "status": "out_of_domain" if outside else "in_domain",
            "policy": "clamp_and_flag" if policy == "clamp" else "error",
            "outside_values": outside,
            "input_ranges": arch.get("input_ranges") or {},
        },
    }
    out_path = Path(args.out).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(response, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps({"status": "ok", "out": str(out_path)}, allow_nan=False))


if __name__ == "__main__":
    main()
