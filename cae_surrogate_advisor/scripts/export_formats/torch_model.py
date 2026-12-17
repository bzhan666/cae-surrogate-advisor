"""Standalone PyTorch inference for exported surrogate checkpoints.

This module is copied into each torch export as ``predict.py``.  Keep it free
of repository-relative imports so the artifact stays self-contained.
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError as exc:  # pragma: no cover - reported by the exporter
    raise SystemExit(f"torch unavailable: {exc}") from exc


def _output_names(config: dict) -> list[str]:
    return list(
        config.get("output_names")
        or config.get("field_names")
        or [config.get("field_name", "field")]
    )


def _poly_features(raw: "torch.Tensor", degree: int) -> "torch.Tensor":
    columns = [raw]
    for order in range(2, int(degree) + 1):
        for combo in combinations_with_replacement(range(raw.shape[1]), order):
            product = raw[:, combo[0]]
            for index in combo[1:]:
                product = product * raw[:, index]
            columns.append(product.unsqueeze(1))
    return torch.cat(columns, dim=1)


def _interp1(
    query: "torch.Tensor", xp: "torch.Tensor", fp: "torch.Tensor",
) -> "torch.Tensor":
    if xp.numel() == 1:
        return fp.repeat(query.numel())
    index = torch.searchsorted(xp, query.clamp(xp[0], xp[-1]))
    index = index.clamp(1, xp.numel() - 1)
    x0, x1 = xp[index - 1], xp[index]
    weight = ((query - x0) / (x1 - x0)).clamp(0.0, 1.0)
    return fp[index - 1] * (1.0 - weight) + fp[index] * weight


def _interp_params(
    parameters: "torch.Tensor", matrix: "torch.Tensor", query: "torch.Tensor",
) -> "torch.Tensor":
    if parameters.numel() == 1:
        return matrix[0:1, :].expand(query.numel(), matrix.shape[1])
    index = torch.searchsorted(
        parameters, query.clamp(parameters[0], parameters[-1]),
    )
    index = index.clamp(1, parameters.numel() - 1)
    x0, x1 = parameters[index - 1], parameters[index]
    weight = ((query - x0) / (x1 - x0)).clamp(0.0, 1.0).unsqueeze(1)
    return matrix[index - 1] * (1.0 - weight) + matrix[index] * weight


def _uniform_dt(time: "torch.Tensor") -> float:
    if time.numel() <= 1:
        return 1.0
    steps = time[1:] - time[:-1]
    if bool((steps <= 0).any()):
        raise ValueError("time must be strictly increasing")
    dt = float(steps[0])
    if not bool(torch.allclose(steps, steps[0], rtol=1e-5, atol=1e-12)):
        raise ValueError("time must have a uniform time step")
    return dt


def _ordered_kernel_keys(config: dict, input_name: str, parameters: "torch.Tensor") -> list[str]:
    prefix = f"kernel__{input_name}__"
    candidates = [key for key in config["kernel_keys"] if key.startswith(prefix)]
    if len(candidates) != parameters.numel():
        raise ValueError(
            f"expected {parameters.numel()} kernels for input {input_name!r}, "
            f"found {len(candidates)}"
        )
    ordered: list[str] = []
    for value in parameters.tolist():
        match = None
        for key in candidates:
            try:
                candidate = float(key[len(prefix):])
            except ValueError:
                continue
            if abs(candidate - float(value)) <= 1e-9 * max(1.0, abs(float(value))):
                match = key
                break
        if match is None:
            raise ValueError(
                f"missing kernel for input {input_name!r} at parameter {value:g}"
            )
        ordered.append(match)
    return ordered


class SurrogateModel:
    """Plain tensor container plus NumPy-compatible forward passes."""

    def __init__(self, config: dict, arrays: dict[str, np.ndarray]):
        self.config = dict(config)
        self.arrays = {
            name: torch.as_tensor(np.asarray(value), dtype=torch.float64)
            for name, value in arrays.items()
        }

    def state_dict(self) -> dict[str, "torch.Tensor"]:
        return dict(self.arrays)

    @classmethod
    def load(cls, package_dir: str | Path) -> "SurrogateModel":
        root = Path(package_dir)
        config = json.loads((root / "config.json").read_text(encoding="utf-8-sig"))
        state = torch.load(root / "model.pt", map_location="cpu")
        arrays = {name: value.numpy() for name, value in state.items()}
        return cls(config, arrays)

    def _tensor(self, request: dict, name: str) -> "torch.Tensor":
        return torch.as_tensor(
            np.asarray(request["inputs"][name], dtype=float), dtype=torch.float64,
        )

    def _static(self, request: dict) -> dict[str, "torch.Tensor"]:
        config = self.config
        names = list(config["input_names"])
        active = [bool(value) for value in config["active_inputs"]]
        columns = [self._tensor(request, name).reshape(-1)[0] for name in names]
        raw = torch.stack(columns)[active]
        mean = self.arrays["mu_mean"][active]
        scale = self.arrays["mu_std"][active]
        features = (raw - mean) / scale
        if config.get("affine", True):
            features = torch.cat([features.new_ones(1), features])
        flat = features @ self.arrays["B"]
        n_points = max(int(config.get("n_points") or 1), 1)
        sizes = [
            int(value) for value in (
                config.get("field_sizes")
                or [int(self.arrays["B"].shape[1] // n_points)]
            )
        ]
        field = flat.reshape(n_points, sum(sizes))
        outputs: dict[str, "torch.Tensor"] = {}
        offset = 0
        for name, size in zip(_output_names(config), sizes):
            outputs[name] = field[:, offset:offset + size]
            offset += size
        return outputs

    def _narx(self, request: dict) -> dict[str, "torch.Tensor"]:
        config = self.config
        names = list(config["input_names"])
        u = torch.stack([self._tensor(request, name).reshape(-1) for name in names], dim=1)
        n_steps = u.shape[0]
        memory = int(config.get("memory", 1))
        n_output = self.arrays["intercept"].shape[0]
        if n_steps < memory:
            raise ValueError("request is shorter than the model memory")
        degree = int(config.get("degree", 1))
        mean = self.arrays["mean"]
        scale = self.arrays["scale"]
        coefficients = self.arrays["coefficients"]
        intercept = self.arrays["intercept"]
        initial_outputs = request.get("initial_outputs")
        initial_state = (
            torch.as_tensor(np.asarray(initial_outputs, dtype=float), dtype=torch.float64)
            if initial_outputs is not None else u.new_zeros((memory, n_output))
        )
        if initial_state.shape != (memory, n_output):
            raise ValueError("initial_outputs must be [memory,output_dim]")
        history = torch.cat([initial_state, u[:memory]], dim=1)
        if request.get("initial_history") is not None:
            history = torch.as_tensor(
                np.asarray(request["initial_history"], dtype=float), dtype=torch.float64,
            )
            if history.shape[1] != memory + u.shape[1]:
                raise ValueError("initial_history must be [steps,memory+input_dim]")
        rows: list["torch.Tensor"] = []
        for index in range(n_steps):
            raw = history[-memory:].reshape(1, -1)
            feature = _poly_features((raw - mean) / scale, degree)
            value = (feature @ coefficients.T + intercept).reshape(-1)
            if not bool(torch.isfinite(value).all()) or float(value.abs().max()) > 1e8:
                raise ValueError("non-finite or diverged rollout")
            rows.append(value)
            history = torch.cat(
                [history[1:], torch.cat([value.reshape(1, -1), u[index:index + 1]], dim=1)],
                dim=0,
            )
        result = torch.stack(rows)
        return {
            name: result[:, index]
            for index, name in enumerate(_output_names(config))
        }

    def _lti(self, request: dict) -> dict[str, "torch.Tensor"]:
        config = self.config
        names = list(config["input_names"])
        u = torch.stack([self._tensor(request, name).reshape(-1) for name in names], dim=1)
        n_steps = u.shape[0]
        dt = float(config.get("sample_period", 1.0))
        raw_time = request.get("time")
        if raw_time is not None:
            time = torch.as_tensor(np.asarray(raw_time, dtype=float), dtype=torch.float64)
            if time.numel() != n_steps:
                raise ValueError("time and inputs must have the same length")
            request_dt = _uniform_dt(time)
            if abs(request_dt - dt) > 1e-9 * max(1.0, dt):
                raise ValueError(
                    "torch LTI export is discretized for sample_period="
                    f"{dt:g}; request dt {request_dt:g} differs"
                )
        state = u.new_zeros(self.arrays["Ad"].shape[0])
        rows: list["torch.Tensor"] = []
        for index in range(n_steps):
            value = self.arrays["C"] @ state + self.arrays["D"] @ u[index]
            rows.append(value)
            state = self.arrays["Ad"] @ state + self.arrays["Bd"] @ u[index]
        result = torch.stack(rows)
        return {
            name: result[:, index]
            for index, name in enumerate(_output_names(config))
        }

    def _lpv(self, request: dict) -> dict[str, "torch.Tensor"]:
        config = self.config
        names = list(config["input_names"])
        outputs = _output_names(config)
        u = torch.stack([self._tensor(request, name).reshape(-1) for name in names], dim=1)
        n_steps = u.shape[0]
        parameters = self.arrays["parameters"].reshape(-1)
        package_time = self.arrays["time"]
        package_dt = _uniform_dt(package_time)
        raw_time = request.get("time")
        if raw_time is None:
            time = torch.arange(n_steps, dtype=torch.float64) * package_dt
        else:
            time = torch.as_tensor(np.asarray(raw_time, dtype=float), dtype=torch.float64)
            if time.numel() != n_steps:
                raise ValueError("time and inputs must have the same length")
        dt = _uniform_dt(time)
        if abs(dt - package_dt) > 1e-9 * max(1.0, package_dt):
            raise ValueError(
                "torch LPV export requires the request time step to match the "
                f"exported kernel dt {package_dt:g}"
            )
        raw_schedule_time = request.get("schedule_time")
        raw_schedule_value = request.get("schedule_value")
        schedule_time = (
            torch.as_tensor(np.asarray(raw_schedule_time, dtype=float), dtype=torch.float64)
            if raw_schedule_time is not None else self.arrays["schedule_time"]
        )
        schedule_value = (
            torch.as_tensor(np.asarray(raw_schedule_value, dtype=float), dtype=torch.float64)
            if raw_schedule_value is not None else self.arrays["schedule_value"]
        )
        if schedule_time.numel() != schedule_value.numel():
            raise ValueError("schedule_time and schedule_value lengths differ")
        stacks: dict[str, "torch.Tensor"] = {}
        for name in names:
            keys = _ordered_kernel_keys(config, name, parameters)
            stacks[name] = torch.stack([self.arrays[key] for key in keys])
            stacks[name] = stacks[name][:, :, :len(outputs)]
        p_at_time = _interp1(time, schedule_time, schedule_value)
        clamped_p = p_at_time.clamp(parameters[0], parameters[-1])
        prediction = u.new_zeros((n_steps, len(outputs)))
        for lag in range(n_steps):
            count = n_steps - lag
            p_slice = clamped_p[:count]
            for input_index, name in enumerate(names):
                matrix = stacks[name][:, lag, :]
                response = _interp_params(parameters, matrix, p_slice)
                prediction[lag:] += (
                    dt * u[:count, input_index]
                ).unsqueeze(1) * response
        return {
            name: prediction[:, index]
            for index, name in enumerate(outputs)
        }

    def evaluate(self, request: dict) -> dict[str, np.ndarray]:
        model_type = self.config["model_type"]
        if model_type == "affine_field_basis":
            outputs = self._static(request)
        elif model_type == "polynomial_narx":
            outputs = self._narx(request)
        elif model_type == "continuous_lti_state_space":
            outputs = self._lti(request)
        elif model_type == "causal_lpv_convolution":
            outputs = self._lpv(request)
        else:
            raise ValueError(f"unsupported portable model type: {model_type}")
        return {name: value.detach().numpy() for name, value in outputs.items()}


def predict(package_dir: str | Path, request: dict) -> dict:
    model = SurrogateModel.load(package_dir)
    outputs = model.evaluate(request)
    model_type = model.config["model_type"]
    if model_type == "affine_field_basis":
        shape = [1, sum(int(value.size) for value in outputs.values())]
        values = np.concatenate(
            [np.asarray(value).reshape(1, -1) for value in outputs.values()], axis=1,
        )
    else:
        values = np.column_stack([np.asarray(value) for value in outputs.values()])
        shape = list(values.shape)
    return {
        "model_type": model_type,
        "shape": shape,
        "finite": bool(np.isfinite(values).all()),
        "output_names": _output_names(model.config),
        "outputs": {name: np.asarray(value).tolist() for name, value in outputs.items()},
        "applicability_guard": "not_embedded",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True, type=Path)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_text(encoding="utf-8-sig"))
    response = predict(args.package, request)
    text = json.dumps(response, allow_nan=False)
    if args.out:
        args.out.write_text(text, encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
