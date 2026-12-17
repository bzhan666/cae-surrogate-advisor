"""Deterministic ONNX builders for portable NumPy surrogate contracts."""
from __future__ import annotations

from itertools import combinations_with_replacement
from pathlib import Path
from typing import Any

import numpy as np

try:
    import onnx
    from onnx import TensorProto, helper, numpy_helper
except ImportError as exc:
    onnx = None  # type: ignore[assignment]
    TensorProto = None  # type: ignore[assignment,misc]
    helper = None  # type: ignore[assignment]
    numpy_helper = None  # type: ignore[assignment]
    _ONNX_ERROR = exc

try:
    from ..surrogate_inference import discretize_zoh
    from ..surrogate_inference import predict as reference_predict
except ImportError:
    try:
        from surrogate_inference import discretize_zoh  # type: ignore[no-redef]
        from surrogate_inference import predict as reference_predict  # type: ignore[no-redef]
    except ImportError as exc:
        discretize_zoh = None  # type: ignore[assignment,no-redef]
        reference_predict = None  # type: ignore[assignment,no-redef]
        _REFERENCE_ERROR = exc

try:
    from .contract import load_fit_result
except ImportError:
    from contract import load_fit_result  # type: ignore[no-redef]

try:
    from .common import metrics, sha256
except ImportError:
    from common import metrics, sha256  # type: ignore[no-redef]


_DTYPES = {"float32": TensorProto.FLOAT, "float64": TensorProto.DOUBLE}
_THRESHOLDS = {"float64": 1.0e-8, "float32": 1.0e-4}


def _initializer(name: str, value: np.ndarray, dtype: str):
    return numpy_helper.from_array(np.asarray(value, dtype=dtype), name)


def _constant(name: str, value: np.ndarray, dtype: str):
    return helper.make_node(
        "Constant", [], [name],
        value=numpy_helper.from_array(np.asarray(value, dtype=dtype), name),
    )


def _poly_feature_nodes(
    standardized: str, degree: int, width: int, prefix: str, dtype: str
) -> tuple[list, str]:
    """Build NumPy-compatible PolynomialFeatures(include_bias=False) columns."""
    columns: list[str] = []
    nodes: list = []
    for column in range(width):
        gather_index = f"{prefix}_gi{column}"
        output = f"{prefix}_c{column}"
        nodes.append(helper.make_node(
            "Constant", [], [gather_index],
            value=numpy_helper.from_array(np.asarray([column], dtype=dtype), gather_index),
        ))
        nodes.append(helper.make_node("Gather", [standardized, gather_index], [output], axis=1))
        columns.append(output)
    feature_columns = list(range(width))
    for order in range(2, degree + 1):
        for combo in combinations_with_replacement(feature_columns, order):
            output = f"{prefix}_x{len(columns)}"
            for source_index, source in enumerate(combo):
                if source_index == 0:
                    source_name = columns[source]
                    if len(combo) == 1:
                        nodes.append(helper.make_node("Identity", [source_name], [output]))
                        continue
                    nodes.append(helper.make_node("Mul", [source_name, source_name], [output]))
                    continue
                next_output = f"{prefix}_x{len(columns) + source_index}"
                nodes.append(helper.make_node("Mul", [output, columns[source]], [next_output]))
                output = next_output
            columns.append(output)
    # Remove temporary duplicate bookkeeping names.
    if len(columns) == 1:
        return nodes, columns[0]
    output = f"{prefix}_features"
    nodes.append(helper.make_node("Concat", columns, [output], axis=1))
    return nodes, output


def _value_info(name: str, dtype: str, shape: list) -> Any:
    return helper.make_tensor_value_info(name, _DTYPES[dtype], shape)


def _static_graph(model: dict, npz: np.lib.npyio.NpzFile, dtype: str) -> Any:
    input_names = list(model["input_names"])
    output_names = list(model.get("output_names") or model["field_names"])
    active = np.flatnonzero(np.asarray(model["active_inputs"], dtype=bool))
    if not len(active):
        raise ValueError("affine ONNX export requires at least one active input")
    active_mean = np.zeros((1, len(input_names)), dtype=float)
    active_std = np.ones((1, len(input_names)), dtype=float)
    active_mean[0, active] = np.asarray(npz["mu_mean"], dtype=float).reshape(1, -1)
    active_std[0, active] = np.asarray(npz["mu_std"], dtype=float).reshape(1, -1)
    nodes: list = []
    reshaped = []
    for index in active:
        input_name, node_name = input_names[index], f"active_{index}_2d"
        nodes.append(_constant(f"active_{index}_shape", np.asarray([-1, 1]), "int64"))
        nodes.append(helper.make_node("Reshape", [input_name, f"active_{index}_shape"], [node_name]))
        reshaped.append(node_name)
    nodes.append(helper.make_node("Concat", reshaped, ["active_raw"], axis=1))
    nodes.append(helper.make_node("Sub", ["active_raw", "active_mean"], ["centered"]))
    nodes.append(helper.make_node("Div", ["centered", "active_std"], ["standardized"]))
    if model.get("affine", True):
        nodes.append(_constant("bias_column", np.ones((1, 1)), dtype))
        nodes.append(helper.make_node("Concat", ["standardized", "bias_column"], ["features"], axis=1))
        feature_name = "features"
    else:
        feature_name = "standardized"
    nodes.append(helper.make_node("Gemm", [feature_name, "basis"], ["field_flat"]))
    if len(output_names) == 1:
        nodes.append(helper.make_node("Identity", ["field_flat"], [output_names[0]]))
    else:
        nodes.append(helper.make_node(
            "Split", ["field_flat"], output_names, axis=1, num_outputs=len(output_names)
        ))
    initializers = [
        _initializer("active_mean", active_mean, dtype),
        _initializer("active_std", active_std, dtype),
        _initializer("basis", np.asarray(npz["B"], dtype=float), dtype),
    ]
    return helper.make_graph(
        nodes, "affine_field_basis",
        [_value_info(name, dtype, ["batch"]) for name in input_names],
        [_value_info(name, dtype, ["batch", "width"]) for name in output_names],
        initializers,
    )


def _dynamic_graph(model: dict, npz: np.lib.npyio.NpzFile, dtype: str) -> Any:
    input_names, output_names = model["input_names"], model["output_names"]
    memory, degree = int(model.get("memory", 1)), int(model.get("degree", 1))
    n_input, n_output = len(input_names), len(output_names)
    raw_width = memory * (n_input + n_output)
    nodes: list = []
    outer_nodes: list = []
    initializers: list = []
    prefix = "body"
    outer_nodes.append(helper.make_node(
        "Concat", input_names, ["combined_sequence"], axis=0
    ))
    outer_nodes.append(helper.make_node(
        "Reshape", ["combined_sequence", "combined_shape"], ["body_u"]
    ))
    initializers.append(_initializer("combined_shape", np.asarray([1, -1]), "int64"))
    nodes.append(helper.make_node("Reshape", ["body_state", "body_state_shape"], ["body_raw"]))
    initializers.append(_initializer("body_state_shape", np.asarray([-1]), "int64"))
    nodes.append(helper.make_node("Sub", ["body_raw", "body_mean"], ["body_centered"]))
    nodes.append(helper.make_node("Div", ["body_centered", "body_scale"], ["body_std"]))
    feature_nodes, feature_name = _poly_feature_nodes("body_std", degree, raw_width, prefix, dtype)
    nodes.extend(feature_nodes)
    nodes.append(helper.make_node("MatMul", [feature_name, "body_coefficients"], ["body_value_mm"]))
    nodes.append(helper.make_node("Add", ["body_value_mm", "body_intercept"], ["body_y1"]))
    nodes.append(helper.make_node(
        "Slice", ["body_state", "body_slice_starts", "body_slice_ends", "body_slice_axes"], ["body_old"]
    ))
    nodes.append(helper.make_node("Concat", ["body_y1", "body_u", "body_old"], ["body_next"], axis=0))
    initializers.extend([
        _initializer("body_mean", np.asarray(model["mean"], dtype=float).reshape(1, -1), dtype),
        _initializer("body_scale", np.asarray(model["scale"], dtype=float).reshape(1, -1), dtype),
        _initializer("body_coefficients", np.asarray(model["coefficients"], dtype=float), dtype),
        _initializer("body_intercept", np.asarray(model["intercept"], dtype=float).reshape(1, -1), dtype),
        _initializer("body_slice_starts", np.asarray([1]), "int64"),
        _initializer("body_slice_ends", np.asarray([2**63 - 1]), "int64"),
        _initializer("body_slice_axes", np.asarray([0]), "int64"),
    ])
    body_inputs = [
        helper.make_tensor_value_info("loop_iteration", TensorProto.INT64, []),
        helper.make_tensor_value_info("condition", TensorProto.BOOL, []),
        _value_info("body_state", dtype, [memory, raw_width]),
        _value_info("body_u", dtype, [1, n_input]),
    ]
    body_outputs = [
        _value_info("body_y1", dtype, [1, n_output]),
        _value_info("body_next", dtype, [memory, raw_width]),
    ]
    body = helper.make_graph(
        nodes, "polynomial_narx_body", body_inputs, body_outputs, initializers
    )
    trip_nodes = [
        helper.make_node("Shape", ["combined_sequence"], ["trip_shape"]),
        helper.make_node("Gather", ["trip_shape", "zero_index"], ["trip_count"], axis=0),
        helper.make_node("Constant", [], ["condition"], value=numpy_helper.from_array(
            np.asarray(True, dtype=bool), "condition"
        )),
    ]
    scan = helper.make_node(
        "Loop", ["trip_count", "condition", "initial_state"], ["scan_y", "unused_state", "unused_loop"],
        body=body,
    )
    if len(output_names) == 1:
        output_nodes = [helper.make_node("Identity", ["scan_y"], [output_names[0]])]
    else:
        output_nodes = [helper.make_node(
            "Split", ["scan_y"], output_names, axis=1, num_outputs=n_output
        )]
    initial_state = np.zeros((memory, raw_width), dtype=dtype)
    graph_nodes = [*outer_nodes, *trip_nodes, scan, *output_nodes]
    graph_initializers = [
        _initializer("combined_shape", np.asarray([1, -1]), "int64"),
        _initializer("initial_state", initial_state, dtype),
        _initializer("zero_index", np.asarray([0]), "int64"),
    ]
    return helper.make_graph(
        graph_nodes, "polynomial_narx",
        [_value_info(name, dtype, ["sequence"]) for name in input_names],
        [_value_info(name, dtype, ["sequence"]) for name in output_names],
        graph_initializers,
    )


def _lti_graph(model: dict, npz: np.lib.npyio.NpzFile, dtype: str) -> Any:
    input_names, output_names = model["input_names"], model["output_names"]
    a = np.asarray(npz["A"], dtype=float)
    b = np.asarray(npz["B"], dtype=float)
    c = np.asarray(npz["C"], dtype=float)
    d = np.asarray(npz["D"], dtype=float)
    ad, bd = discretize_zoh(a, b, 1.0)
    n_input, n_output, n_state = len(input_names), len(output_names), a.shape[0]
    outer_nodes = [
        helper.make_node("Concat", input_names, ["combined_sequence"], axis=0),
        helper.make_node("Reshape", ["combined_sequence", "u_shape"], ["u"]),
    ]
    nodes = []
    nodes.extend([
        helper.make_node("MatMul", ["state", "c_t"], ["y_state"]),
        helper.make_node("MatMul", ["u", "d_t"], ["y_input"]),
        helper.make_node("Add", ["y_state", "y_input"], ["y"]),
        helper.make_node("MatMul", ["state", "ad_t"], ["x_state"]),
        helper.make_node("MatMul", ["u", "bd_t"], ["x_input"]),
        helper.make_node("Add", ["x_state", "x_input"], ["next_state"]),
    ])
    initializers = [
        _initializer("c_t", c.T, dtype), _initializer("d_t", d.T, dtype),
        _initializer("ad_t", ad.T, dtype), _initializer("bd_t", bd.T, dtype),
        _initializer("u_shape", np.asarray([1, -1]), "int64"),
    ]
    body_inputs = [
        helper.make_tensor_value_info("loop_iteration", TensorProto.INT64, []),
        helper.make_tensor_value_info("condition", TensorProto.BOOL, []),
        _value_info("state", dtype, [n_state]),
        _value_info("u", dtype, [1, n_input]),
    ]
    body = helper.make_graph(
        nodes, "lti_body", body_inputs,
        [_value_info("y", dtype, [1, n_output]), _value_info("next_state", dtype, [n_state])],
        initializers,
    )
    trip_nodes = [
        helper.make_node("Shape", ["combined_sequence"], ["trip_shape"]),
        helper.make_node("Gather", ["trip_shape", "zero_index"], ["trip_count"], axis=0),
        helper.make_node("Constant", [], ["condition"], value=numpy_helper.from_array(
            np.asarray(True, dtype=bool), "condition"
        )),
    ]
    scan = helper.make_node(
        "Loop", ["trip_count", "condition", "initial_state"], ["scan_y", "unused_state", "unused_loop"],
        body=body,
    )
    if n_output == 1:
        output_nodes = [helper.make_node("Identity", ["scan_y"], [output_names[0]])]
    else:
        output_nodes = [helper.make_node(
            "Split", ["scan_y"], output_names, axis=1, num_outputs=n_output
        )]
    return helper.make_graph(
        [*outer_nodes, *trip_nodes, scan, *output_nodes], "continuous_lti_state_space",
        [_value_info(name, dtype, ["sequence"]) for name in input_names],
        [_value_info(name, dtype, ["sequence"]) for name in output_names],
        [
            _initializer("u_shape", np.asarray([1, -1]), "int64"),
            _initializer("initial_state", np.zeros(n_state), dtype),
            _initializer("zero_index", np.asarray([0]), "int64"),
        ],
    )


def _linear_parameter_nodes(
    kernel_name: str, parameter_name: str, parameters: np.ndarray, output: str,
    dtype: str, prefix: str,
) -> list:
    nodes: list = []
    nodes.append(_constant(f"{prefix}_one", np.asarray(1.0), dtype))
    if parameters.size == 1:
        nodes.append(helper.make_node("Gather", [kernel_name, f"{prefix}_only"], [output], axis=0))
        nodes.append(_constant(f"{prefix}_only", np.asarray([0]), "int64"))
        return nodes
    segments = []
    for index in range(parameters.size - 1):
        low, high = float(parameters[index]), float(parameters[index + 1])
        local = f"{prefix}_local_{index}"
        low_value = f"{prefix}_low_{index}"
        high_value = f"{prefix}_high_{index}"
        weight_low = f"{prefix}_wl_{index}"
        weight_high = f"{prefix}_wh_{index}"
        segment = f"{prefix}_segment_{index}"
        nodes.extend([
            _constant(low_value, np.asarray(low), dtype),
            _constant(high_value, np.asarray(high), dtype),
            _constant(f"{prefix}_width_{index}", np.asarray(high - low), dtype),
        ])
        nodes.append(helper.make_node("Clip", [parameter_name, low_value, high_value], [f"{prefix}_clip_{index}"]))
        nodes.append(helper.make_node("Sub", [f"{prefix}_clip_{index}", low_value], [local]))
        normalized = f"{prefix}_normalized_{index}"
        nodes.append(helper.make_node("Div", [local, f"{prefix}_width_{index}"], [normalized]))
        nodes.append(helper.make_node("Sub", [f"{prefix}_one", normalized], [weight_low]))
        nodes.append(helper.make_node("Gather", [kernel_name, low_value], [weight_high], axis=0))
        nodes.append(helper.make_node("Gather", [kernel_name, high_value], [f"{prefix}_kh_{index}"], axis=0))
        scaled_low = f"{prefix}_wl_scaled_{index}"
        scaled_high = f"{prefix}_wh_scaled_{index}"
        nodes.append(helper.make_node("Mul", [weight_high, weight_low], [scaled_low]))
        nodes.append(helper.make_node("Mul", [f"{prefix}_kh_{index}", normalized], [scaled_high]))
        nodes.append(helper.make_node("Add", [scaled_low, scaled_high], [segment]))
        segments.append(segment)
    value = segments[0]
    for index, segment in enumerate(segments[1:], 1):
        low, high = float(parameters[index]), float(parameters[index + 1])
        low_name = f"{prefix}_mask_low_{index}"
        high_name = f"{prefix}_mask_high_{index}"
        mask = f"{prefix}_mask_{index}"
        output_mask = f"{prefix}_masked_{index}"
        nodes.extend([
            _constant(low_name, np.asarray(low), dtype),
            _constant(high_name, np.asarray(high), dtype),
        ])
        nodes.extend([
            helper.make_node("GreaterOrEqual", [parameter_name, low_name], [f"{prefix}_ge_{index}"]),
            helper.make_node("LessOrEqual", [parameter_name, high_name], [f"{prefix}_le_{index}"]),
            helper.make_node("And", [f"{prefix}_ge_{index}", f"{prefix}_le_{index}"], [mask]),
            helper.make_node("Where", [mask, segment, value], [output_mask]),
        ])
        value = output_mask
    nodes.append(helper.make_node("Identity", [value], [output]))
    return nodes


def _ranges(model: dict, names: list[str]) -> dict:
    ranges = model.get("input_ranges") or {}
    return {
        name: [float(x) for x in ranges.get(name, [0.0, 1.0])] for name in names
    }


def _requests(model: dict, npz: np.lib.npyio.NpzFile) -> list[dict]:
    model_type = model["model_type"]
    names = list(model["input_names"])
    ranges = _ranges(model, names)
    if model_type == "affine_field_basis":
        requests = []
        for label, values in (
            ("training_domain", [(low + high) * 0.5 for low, high in ranges.values()]),
            ("boundary", [low for low, _ in ranges.values()]),
            ("outside_domain", [high + max(abs(high), 1.0) * 0.1 for _, high in ranges.values()]),
        ):
            requests.append({"request_kind": label, "inputs": dict(zip(names, [[v] for v in values]))})
        return requests
    n_steps = 5
    schedules = {
        "training_domain": [(low + high) * 0.5 for low, high in ranges.values()],
        "boundary": [low for low, _ in ranges.values()],
        "outside_domain": [
            high + max(abs(high), 1.0) * 0.1 for _, high in ranges.values()
        ],
    }
    requests = []
    for label, values in schedules.items():
        request: dict[str, Any] = {
            "request_kind": label,
            "inputs": {name: [values[index]] * n_steps for index, name in enumerate(names)},
        }
        if model_type == "causal_lpv_convolution":
            package_time = np.asarray(npz["time"], dtype=float)
            dt = float(package_time[1] - package_time[0]) if package_time.size > 1 else 1.0
            parameters = np.asarray(npz["parameters"], dtype=float)
            schedule_value = values[0]
            if label == "training_domain":
                schedule_value = float(parameters.mean()) if parameters.size else 0.0
            elif label == "boundary":
                schedule_value = float(parameters.min()) if parameters.size else 0.0
            elif parameters.size:
                schedule_value = float(parameters.max() + max(abs(parameters.max()), 1.0) * 0.1)
            request["time"] = (np.arange(n_steps) * dt).tolist()
            request["schedule_time"] = request["time"]
            request["schedule_value"] = [schedule_value] * n_steps
        else:
            request["time"] = list(range(n_steps))
        requests.append(request)
    return requests


def _reference_array(response: dict, output_names: list[str]) -> np.ndarray:
    outputs = response["outputs"]
    if response["model_type"] == "affine_field_basis":
        return np.concatenate([
            np.asarray(outputs[name], dtype=float).reshape(1, -1)
            for name in output_names
        ], axis=1).reshape(-1)
    return np.column_stack([np.asarray(outputs[name], dtype=float) for name in output_names])


def _onnx_inputs(
    model: dict, request: dict, dtype_name: str,
) -> dict[str, np.ndarray]:
    dtype = np.dtype(dtype_name)
    model_type = model["model_type"]
    result: dict[str, np.ndarray] = {}
    if model_type == "affine_field_basis":
        for name in model["input_names"]:
            result[name] = np.asarray(request["inputs"][name], dtype=dtype)
        return result
    for name in model["input_names"]:
        result[name] = np.asarray(request["inputs"][name], dtype=dtype)
    if model_type == "causal_lpv_convolution":
        result["schedule_time"] = np.asarray(request["schedule_time"], dtype=dtype)
        result["schedule_value"] = np.asarray(request["schedule_value"], dtype=dtype)
    return result


def _onnx_output_array(
    outputs: list[np.ndarray], model: dict,
) -> np.ndarray:
    if model["model_type"] == "affine_field_basis":
        return np.concatenate([np.asarray(item) for item in outputs], axis=1).reshape(-1)
    return np.column_stack([np.asarray(item) for item in outputs])


def _validate_onnx(
    model_path: Path, package_dir: Path, model: dict,
    npz: np.lib.npyio.NpzFile, dtype_name: str,
) -> dict:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        return {"status": "unverified", "reason": f"onnxruntime unavailable: {exc}"}
    session = ort.InferenceSession(
        str(model_path), providers=["CPUExecutionProvider"]
    )
    rows = []
    threshold = _THRESHOLDS[dtype_name]
    for request in _requests(model, npz):
        reference = reference_predict(package_dir, request)
        output_names = list(model.get("output_names") or model["field_names"])
        expected = _reference_array(reference, output_names)
        feed = _onnx_inputs(model, request, dtype_name)
        candidate = _onnx_output_array(session.run(output_names, feed), model)
        row = {"request_kind": request["request_kind"], **metrics(expected, candidate)}
        rows.append(row)
    worst_rel = max((item["rel_L2"] for item in rows), default=1.0)
    return {
        "status": "ok",
        "requests": len(rows),
        "request_kinds": ["training_domain", "boundary", "outside_domain"],
        "rows": rows,
        "max_rel_L2": worst_rel,
        "threshold": threshold,
        "threshold_pass": bool(worst_rel <= threshold),
    }


def export(
    model_json: str | Path,
    npz_path: str | Path,
    out_dir: str | Path,
    *,
    validate: bool = True,
    onnx_dtype: str = "float32",
) -> dict:
    """Export a portable fit contract as a checked ONNX model."""
    if onnx is None:
        return {
            "status": "skipped",
            "reason": f"onnx unavailable: {_ONNX_ERROR}",
            "applicability_guard": "not_embedded",
        }
    if onnx_dtype not in _DTYPES:
        raise ValueError("onnx_dtype must be 'float32' or 'float64'")
    model, npz = load_fit_result(model_json, npz_path)
    model_type = model["model_type"]
    builder = _BUILDERS.get(model_type)
    if builder is None:
        return {
            "status": "unsupported",
            "reason": f"ONNX export does not yet support {model_type}",
            "applicability_guard": "not_embedded",
        }
    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.onnx"
    graph = builder(model, npz, onnx_dtype)
    proto = helper.make_model(
        graph, producer_name="cae-surrogate-advisor", opset_imports=[
            helper.make_operatorsetid("", 18)
        ]
    )
    proto.ir_version = 8
    onnx.checker.check_model(proto)
    onnx.save(proto, str(model_path))
    validation: dict = {"status": "unverified", "reason": "validation was disabled"}
    if validate:
        try:
            validation = _validate_onnx(
                model_path, Path(model_json).parent.parent, model, npz, onnx_dtype
            )
        except Exception as exc:
            validation = {"status": "unverified", "reason": f"roundtrip failed: {exc}"}
    return {
        "status": "ok",
        "file": str(model_path),
        "sha256": sha256(model_path),
        "opset": 18,
        "ir_version": proto.ir_version,
        "dtype": onnx_dtype,
        "validation": validation,
        "applicability_guard": "not_embedded",
        "model_type": model_type,
    }


def _lpv_graph(model: dict, npz: np.lib.npyio.NpzFile, dtype: str) -> Any:
    input_names = list(model["input_names"])
    output_names = list(model["output_names"])
    parameters = np.asarray(npz["parameters"], dtype=float).reshape(-1)
    horizon = int((model.get("domain_guard") or {}).get("kernel_steps") or 0)
    if horizon <= 0:
        raise ValueError("LPV ONNX export requires a positive kernel_steps value")
    all_keys = list(model["kernel_keys"])
    n_input, n_output = len(input_names), len(output_names)
    initializers = []
    kernel_arrays = []
    for input_name in input_names:
        prefix = f"kernel__{input_name}__"
        keys = [key for key in all_keys if key.startswith(prefix)]
        if len(keys) != parameters.size:
            raise ValueError(f"LPV input {input_name!r} does not have one kernel per parameter")
        stack = np.stack([
            np.asarray(npz[key], dtype=float).reshape(horizon, -1)[:, :n_output]
            for key in keys
        ], axis=0)
        if stack.shape != (parameters.size, horizon, n_output):
            raise ValueError(f"LPV kernel shape mismatch for {input_name!r}: {stack.shape}")
        kernel_arrays.append(stack)
    initializers.append(_initializer("kernel_stack", np.stack(kernel_arrays, axis=1), dtype))
    nodes = [helper.make_node("Identity", ["schedule_time"], ["schedule_time_consumed"])]
    u_names = []
    for index, name in enumerate(input_names):
        nodes.append(helper.make_node("Reshape", [name, f"u_shape_{index}"], [f"u_{index}"]))
        initializers.append(_initializer(f"u_shape_{index}", np.asarray([1, 1]), "int64"))
        u_names.append(f"u_{index}")
    nodes.extend([
        helper.make_node("Reshape", ["schedule_value", "p_shape"], ["p_scalar"]),
        helper.make_node("Reshape", ["valid_one", "valid_shape"], ["valid_scalar"]),
    ])
    initializers.extend([
        _initializer("valid_one", np.asarray(1.0), dtype),
        _initializer("valid_shape", np.asarray([1, 1]), "int64"),
        _initializer("p_shape", np.asarray([1, 1]), "int64"),
    ])
    for lag in range(horizon):
        prefix = f"lag_{lag}"
        slice_specs = [
            (f"{prefix}_u", 0, n_input),
            (f"{prefix}_p", n_input, n_input + 1),
            (f"{prefix}_valid", n_input + 1, n_input + 2),
        ]
        for output, start, end in slice_specs:
            nodes.append(helper.make_node(
                "Slice", ["body_state", f"{output}_starts", f"{output}_ends", f"{output}_axes"],
                [output],
            ))
        nodes.append(
            helper.make_node("Gather", ["kernel_stack", f"{prefix}_index"], [f"{prefix}_kernel"], axis=1),
        )
        nodes.extend(_linear_parameter_nodes(
            f"{prefix}_kernel", f"{prefix}_p", parameters, f"{prefix}_kernel_1d", dtype, prefix
        ))
        nodes.extend([
            helper.make_node("MatMul", [f"{prefix}_u", f"{prefix}_kernel_1d"], [f"{prefix}_response"]),
            helper.make_node("Mul", [f"{prefix}_response", f"{prefix}_valid"], [f"{prefix}_weighted"]),
        ])
        initializers.append(_initializer(f"{prefix}_index", np.asarray(lag), "int64"))
        for output, start, end in slice_specs:
            initializers.extend([
                _initializer(f"{output}_starts", np.asarray([0, start]), "int64"),
                _initializer(f"{output}_ends", np.asarray([1, end]), "int64"),
                _initializer(f"{output}_axes", np.asarray([0, 2]), "int64"),
            ])
    contribution_names = [f"lag_{lag}_weighted" for lag in range(horizon)]
    if horizon == 1:
        nodes.append(helper.make_node("Identity", contribution_names, ["body_y1"]))
    else:
        nodes.append(helper.make_node("Sum", contribution_names, ["body_y1"]))
    nodes.extend([
        helper.make_node(
            "Slice", ["body_state", "new_starts", "new_ends", "new_axes"], ["body_old"],
        ),
        helper.make_node("Concat", [*u_names, "p_scalar", "valid_scalar", "body_old"], ["body_next"], axis=0),
    ])
    initializers.extend([
        _initializer("new_starts", np.asarray([0, 0]), "int64"),
        _initializer("new_ends", np.asarray([horizon - 1, 0]), "int64"),
        _initializer("new_axes", np.asarray([0, 1]), "int64"),
    ])
    body_inputs = [
        helper.make_tensor_value_info("loop_iteration", TensorProto.INT64, []),
        helper.make_tensor_value_info("condition", TensorProto.BOOL, []),
        _value_info("body_state", dtype, [horizon, n_input + 2]),
        *[helper.make_tensor_value_info(name, _DTYPES[dtype], []) for name in input_names],
        helper.make_tensor_value_info("schedule_value", _DTYPES[dtype], []),
    ]
    body = helper.make_graph(
        nodes, "lpv_body", body_inputs,
        [_value_info("body_y1", dtype, [1, n_output]), _value_info("body_next", dtype, [horizon, n_input + 2])],
        initializers,
    )
    scan = helper.make_node(
        "Scan", ["initial_state", *input_names, "schedule_value"], ["scan_y", "unused_state"],
        body=body, num_scan_inputs=n_input + 1,
        scan_input_directions=[0] * (n_input + 1), scan_output_directions=[0],
    )
    if n_output == 1:
        output_nodes = [helper.make_node("Identity", ["scan_y"], [output_names[0]])]
    else:
        output_nodes = [helper.make_node("Split", ["scan_y"], output_names, axis=1, num_outputs=n_output)]
    return helper.make_graph(
        [scan, *output_nodes], "causal_lpv_convolution",
        [
            *[_value_info(name, dtype, ["sequence"]) for name in input_names],
            _value_info("schedule_time", dtype, ["sequence"]),
            _value_info("schedule_value", dtype, ["sequence"]),
        ],
        [_value_info(name, dtype, ["sequence"]) for name in output_names],
        [_initializer("initial_state", np.zeros((horizon, n_input + 2)), dtype)],
    )


_BUILDERS = {
    "affine_field_basis": _static_graph,
    "polynomial_narx": _dynamic_graph,
    "continuous_lti_state_space": _lti_graph,
    "causal_lpv_convolution": _lpv_graph,
}
