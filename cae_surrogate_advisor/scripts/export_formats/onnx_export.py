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
    from ..surrogate_inference import _ordered_kernel_keys, discretize_zoh
    from ..surrogate_inference import predict_unguarded as reference_unguarded
except ImportError:
    try:
        from surrogate_inference import _ordered_kernel_keys, discretize_zoh  # type: ignore[no-redef]
        from surrogate_inference import predict_unguarded as reference_unguarded  # type: ignore[no-redef]
    except ImportError as exc:
        _ordered_kernel_keys = None  # type: ignore[assignment,no-redef]
        discretize_zoh = None  # type: ignore[assignment,no-redef]
        reference_unguarded = None  # type: ignore[assignment,no-redef]
        _REFERENCE_ERROR = exc

try:
    from .common import (
        interpolation_gate,
        metrics,
        output_names,
        probe_requests,
        reference_array,
        sha256,
    )
    from .contract import load_fit_result
except ImportError:
    from common import (  # type: ignore[no-redef]
        interpolation_gate,
        metrics,
        output_names,
        probe_requests,
        reference_array,
        sha256,
    )
    from contract import load_fit_result  # type: ignore[no-redef]


# Built lazily-safe: the module must import without onnx (export() reports
# "onnx unavailable" instead of the import crashing).
_DTYPES: dict[str, Any] = (
    {"float32": TensorProto.FLOAT, "float64": TensorProto.DOUBLE}
    if TensorProto is not None
    else {}
)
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
            value=numpy_helper.from_array(np.asarray([column], dtype=np.int64), gather_index),
        ))
        nodes.append(helper.make_node("Gather", [standardized, gather_index], [output], axis=1))
        columns.append(output)
    for order in range(2, degree + 1):
        for combo in combinations_with_replacement(range(width), order):
            output = f"{prefix}_x{len(columns)}"
            current = columns[combo[0]]
            for position, source in enumerate(combo[1:], 1):
                target = output if position == len(combo) - 1 else f"{prefix}_tmp{len(columns)}_{position}"
                nodes.append(helper.make_node("Mul", [current, columns[source]], [target]))
                current = target
            columns.append(current)
    if len(columns) == 1:
        return nodes, columns[0]
    output = f"{prefix}_features"
    nodes.append(helper.make_node("Concat", columns, [output], axis=1))
    return nodes, output


def _value_info(name: str, dtype: str, shape: list) -> Any:
    return helper.make_tensor_value_info(name, _DTYPES[dtype], shape)


def _static_graph(model: dict, npz: np.lib.npyio.NpzFile, dtype: str) -> Any:
    input_names = list(model["input_names"])
    field_names = output_names(model)
    active = np.flatnonzero(np.asarray(model["active_inputs"], dtype=bool))
    if not len(active):
        raise ValueError("affine ONNX export requires at least one active input")
    active_mean = np.asarray(npz["mu_mean"], dtype=float).reshape(1, -1)[0, active].reshape(1, -1)
    active_std = np.asarray(npz["mu_std"], dtype=float).reshape(1, -1)[0, active].reshape(1, -1)
    nodes: list = []
    reshaped = []
    for position in active:
        input_name, node_name = input_names[position], f"active_{position}_2d"
        nodes.append(_constant(f"active_{position}_shape", np.asarray([-1, 1]), "int64"))
        nodes.append(helper.make_node("Reshape", [input_name, f"active_{position}_shape"], [node_name]))
        reshaped.append(node_name)
    nodes.append(helper.make_node("Concat", reshaped, ["active_raw"], axis=1))
    nodes.append(helper.make_node("Sub", ["active_raw", "active_mean"], ["centered"]))
    nodes.append(helper.make_node("Div", ["centered", "active_std"], ["standardized"]))
    if model.get("affine", True):
        nodes.append(_constant("bias_column", np.ones((1, 1)), dtype))
        nodes.append(helper.make_node("Concat", ["bias_column", "standardized"], ["features"], axis=1))
        feature_name = "features"
    else:
        feature_name = "standardized"
    nodes.append(helper.make_node("Gemm", [feature_name, "basis"], ["field_flat"]))
    n_points = max(int(model.get("n_points") or 1), 1)
    sizes = [int(value) for value in (
        model.get("field_sizes")
        or [int(np.asarray(npz["B"]).shape[1] // n_points)]
    )]
    widths = [n_points * size for size in sizes]
    nodes.append(_constant("field_shape", np.asarray([n_points, sum(sizes)]), "int64"))
    nodes.append(helper.make_node("Reshape", ["field_flat", "field_shape"], ["field_matrix"]))
    if len(field_names) == 1:
        nodes.append(helper.make_node("Identity", ["field_matrix"], ["field_columns_0"]))
    else:
        nodes.append(helper.make_node(
            "Split", ["field_matrix", "split_sizes"], [f"field_columns_{i}" for i in range(len(sizes))], axis=1
        ))
    for index, name in enumerate(field_names):
        nodes.append(_constant(f"flatten_shape_{index}", np.asarray([1, -1]), "int64"))
        nodes.append(helper.make_node(
            "Reshape", [f"field_columns_{index}", f"flatten_shape_{index}"], [name]
        ))
    initializers = [
        _initializer("active_mean", active_mean, dtype),
        _initializer("active_std", active_std, dtype),
        _initializer("basis", np.asarray(npz["B"], dtype=float), dtype),
        _initializer("split_sizes", np.asarray(sizes, dtype=np.int64), "int64"),
    ]
    return helper.make_graph(
        nodes, "affine_field_basis",
        [_value_info(name, dtype, ["batch"]) for name in input_names],
        [_value_info(name, dtype, ["batch", width]) for name, width in zip(field_names, widths)],
        initializers,
    )


def _stack_sequence_nodes(input_names: list[str], prefix: str) -> tuple[list, str]:
    """Stack per-input 1D sequences into a [steps, input] matrix."""
    nodes: list = []
    columns: list[str] = []
    for index, name in enumerate(input_names):
        axes = f"{prefix}_axes_{index}"
        column = f"{prefix}_col_{index}"
        nodes.append(_constant(axes, np.asarray([1], dtype=np.int64), "int64"))
        nodes.append(helper.make_node("Unsqueeze", [name, axes], [column]))
        columns.append(column)
    output = f"{prefix}_sequence"
    nodes.append(helper.make_node("Concat", columns, [output], axis=1))
    return nodes, output


def _scan_output_nodes(scan_name: str, output_names: list[str], prefix: str) -> list:
    """Convert a [steps, output] scan result into named 1D sequences."""
    nodes: list = []
    if len(output_names) == 1:
        nodes.append(_constant(f"{prefix}_squeeze_axes", np.asarray([1], dtype=np.int64), "int64"))
        nodes.append(helper.make_node(
            "Squeeze", [scan_name, f"{prefix}_squeeze_axes"], [output_names[0]]
        ))
        return nodes
    split_names = [f"{prefix}_split_{index}" for index in range(len(output_names))]
    nodes.append(helper.make_node(
        "Split", [scan_name], split_names, axis=1, num_outputs=len(output_names)
    ))
    for index, name in enumerate(output_names):
        axes = f"{prefix}_squeeze_axes_{index}"
        nodes.append(_constant(axes, np.asarray([1], dtype=np.int64), "int64"))
        nodes.append(helper.make_node("Squeeze", [split_names[index], axes], [name]))
    return nodes


def _dynamic_graph(model: dict, npz: np.lib.npyio.NpzFile, dtype: str) -> Any:
    input_names, output_names = model["input_names"], model["output_names"]
    memory, degree = int(model.get("memory", 1)), int(model.get("degree", 1))
    n_input, n_output = len(input_names), len(output_names)
    raw_width = memory * (n_input + n_output)
    coefficients = np.asarray(model["coefficients"], dtype=float)
    if coefficients.ndim == 1:
        coefficients = coefficients.reshape(1, -1)
    if coefficients.ndim != 2 or coefficients.shape[0] != n_output:
        raise ValueError("NARX coefficients must have shape [output, feature]")
    initializers = [
        _initializer("body_state_shape", np.asarray([1, raw_width], dtype=np.int64), "int64"),
        _initializer("body_mean", np.asarray(model["mean"], dtype=float).reshape(1, -1), dtype),
        _initializer("body_scale", np.asarray(model["scale"], dtype=float).reshape(1, -1), dtype),
        _initializer("body_coefficients", coefficients.T, dtype),
        _initializer("body_intercept", np.asarray(model["intercept"], dtype=float).reshape(1, -1), dtype),
        _initializer("body_slice_starts", np.asarray([1], dtype=np.int64), "int64"),
        _initializer("body_slice_ends", np.asarray([2**63 - 1], dtype=np.int64), "int64"),
        _initializer("body_slice_axes", np.asarray([0], dtype=np.int64), "int64"),
        _initializer("body_u_shape", np.asarray([1, n_input], dtype=np.int64), "int64"),
        _initializer("body_y_shape", np.asarray([-1], dtype=np.int64), "int64"),
    ]
    nodes = [
        helper.make_node("Reshape", ["body_state", "body_state_shape"], ["body_raw"]),
        helper.make_node("Sub", ["body_raw", "body_mean"], ["body_centered"]),
        helper.make_node("Div", ["body_centered", "body_scale"], ["body_standardized"]),
    ]
    feature_nodes, feature_name = _poly_feature_nodes(
        "body_standardized", degree, raw_width, "body", dtype
    )
    nodes.extend(feature_nodes)
    nodes.extend([
        helper.make_node("MatMul", [feature_name, "body_coefficients"], ["body_value"]),
        helper.make_node("Add", ["body_value", "body_intercept"], ["body_y_row"]),
        helper.make_node("Reshape", ["body_y_row", "body_y_shape"], ["body_y"]),
        helper.make_node(
            "Slice",
            ["body_state", "body_slice_starts", "body_slice_ends", "body_slice_axes"],
            ["body_old"],
        ),
        helper.make_node("Reshape", ["body_u", "body_u_shape"], ["body_u_row"]),
        helper.make_node("Concat", ["body_y_row", "body_u_row"], ["body_step"], axis=1),
        helper.make_node("Concat", ["body_old", "body_step"], ["body_next"], axis=0),
    ])
    body = helper.make_graph(
        nodes, "polynomial_narx_body",
        [
            _value_info("body_state", dtype, [memory, raw_width]),
            _value_info("body_u", dtype, [n_input]),
        ],
        [
            _value_info("body_next", dtype, [memory, raw_width]),
            _value_info("body_y", dtype, [n_output]),
        ],
        initializers,
    )
    outer_nodes, u_sequence = _stack_sequence_nodes(input_names, "u")
    outer_nodes.extend([
        _constant("initial_slice_starts", np.asarray([0], dtype=np.int64), "int64"),
        _constant("initial_slice_ends", np.asarray([memory], dtype=np.int64), "int64"),
        _constant("initial_slice_axes", np.asarray([0], dtype=np.int64), "int64"),
        helper.make_node(
            "Slice",
            [u_sequence, "initial_slice_starts", "initial_slice_ends", "initial_slice_axes"],
            ["initial_u"],
        ),
        helper.make_node("Concat", ["initial_y", "initial_u"], ["initial_state"], axis=1),
    ])
    scan = helper.make_node(
        "Scan", ["initial_state", u_sequence], ["unused_state", "scan_y"], body=body,
        num_scan_inputs=1, scan_input_axes=[0], scan_output_axes=[0],
        scan_input_directions=[0], scan_output_directions=[0],
    )
    outer_nodes.append(scan)
    outer_nodes.extend(_scan_output_nodes("scan_y", output_names, "out"))
    return helper.make_graph(
        outer_nodes, "polynomial_narx",
        [_value_info(name, dtype, ["sequence"]) for name in input_names],
        [_value_info(name, dtype, ["sequence"]) for name in output_names],
        [_initializer("initial_y", np.zeros((memory, n_output)), dtype)],
    )


def _lti_graph(model: dict, npz: np.lib.npyio.NpzFile, dtype: str) -> Any:
    input_names, output_names = model["input_names"], model["output_names"]
    a = np.asarray(npz["A"], dtype=float)
    b = np.asarray(npz["B"], dtype=float)
    c = np.asarray(npz["C"], dtype=float)
    d = np.asarray(npz["D"], dtype=float)
    dt = float(model.get("sample_period", 1.0))
    ad, bd = discretize_zoh(a, b, dt)
    n_input, n_output, n_state = len(input_names), len(output_names), a.shape[0]
    initializers = [
        _initializer("c_t", c.T, dtype),
        _initializer("d_t", d.T, dtype),
        _initializer("ad_t", ad.T, dtype),
        _initializer("bd_t", bd.T, dtype),
        _initializer("body_state_shape", np.asarray([1, n_state], dtype=np.int64), "int64"),
        _initializer("body_u_shape", np.asarray([1, n_input], dtype=np.int64), "int64"),
        _initializer("body_y_shape", np.asarray([-1], dtype=np.int64), "int64"),
        _initializer("body_next_shape", np.asarray([-1], dtype=np.int64), "int64"),
    ]
    nodes = [
        helper.make_node("Reshape", ["body_state", "body_state_shape"], ["body_state_row"]),
        helper.make_node("Reshape", ["body_u", "body_u_shape"], ["body_u_row"]),
        helper.make_node("MatMul", ["body_state_row", "c_t"], ["body_y_state"]),
        helper.make_node("MatMul", ["body_u_row", "d_t"], ["body_y_input"]),
        helper.make_node("Add", ["body_y_state", "body_y_input"], ["body_y_row"]),
        helper.make_node("Reshape", ["body_y_row", "body_y_shape"], ["body_y"]),
        helper.make_node("MatMul", ["body_state_row", "ad_t"], ["body_x_state"]),
        helper.make_node("MatMul", ["body_u_row", "bd_t"], ["body_x_input"]),
        helper.make_node("Add", ["body_x_state", "body_x_input"], ["body_next_row"]),
        helper.make_node("Reshape", ["body_next_row", "body_next_shape"], ["body_next"]),
    ]
    body = helper.make_graph(
        nodes, "lti_body",
        [_value_info("body_state", dtype, [n_state]), _value_info("body_u", dtype, [n_input])],
        [_value_info("body_next", dtype, [n_state]), _value_info("body_y", dtype, [n_output])],
        initializers,
    )
    outer_nodes, u_sequence = _stack_sequence_nodes(input_names, "u")
    scan = helper.make_node(
        "Scan", ["initial_state", u_sequence], ["unused_state", "scan_y"], body=body,
        num_scan_inputs=1, scan_input_axes=[0], scan_output_axes=[0],
        scan_input_directions=[0], scan_output_directions=[0],
    )
    outer_nodes.append(scan)
    outer_nodes.extend(_scan_output_nodes("scan_y", output_names, "out"))
    return helper.make_graph(
        outer_nodes, "continuous_lti_state_space",
        [_value_info(name, dtype, ["sequence"]) for name in input_names],
        [_value_info(name, dtype, ["sequence"]) for name in output_names],
        [_initializer("initial_state", np.zeros(n_state), dtype)],
    )


def _pod_rbf_graph(model: dict, npz: np.lib.npyio.NpzFile, dtype: str) -> Any:
    input_names = list(model["input_names"])
    output_names = list(
        model.get("output_names") or model.get("field_names") or ["field"]
    )
    if len(output_names) != 1:
        raise ValueError("pod_rbf ONNX export requires exactly one output name")
    centers = np.asarray(npz["centers"], dtype=float)
    weights = np.asarray(npz["weights"], dtype=float)
    basis = np.asarray(npz["basis"], dtype=float)
    pod_mean = np.asarray(npz["pod_mean"], dtype=float)
    mu_mean = np.asarray(npz["mu_mean"], dtype=float).reshape(1, -1)
    mu_std = np.asarray(npz["mu_std"], dtype=float).reshape(1, -1)
    length_scale = float(model.get("length_scale", 1.0))
    if not np.isfinite(length_scale) or length_scale <= 0.0:
        raise ValueError("length_scale must be a positive number")
    nodes: list = []
    columns: list[str] = []
    for index, name in enumerate(input_names):
        shape = f"active_{index}_shape"
        column = f"active_{index}_2d"
        nodes.append(_constant(shape, np.asarray([-1, 1]), "int64"))
        nodes.append(helper.make_node("Reshape", [name, shape], [column]))
        columns.append(column)
    nodes.extend([
        helper.make_node("Concat", columns, ["active_raw"], axis=1),
        helper.make_node("Sub", ["active_raw", "mu_mean"], ["centered"]),
        helper.make_node("Div", ["centered", "mu_std"], ["standardized"]),
        helper.make_node("Sub", ["standardized", "centers"], ["distance"]),
        helper.make_node("Mul", ["distance", "distance"], ["distance_sq"]),
        helper.make_node(
            "ReduceSum", ["distance_sq", "reduce_axes"], ["distance_norm"],
            keepdims=0,
        ),
        helper.make_node(
            "Mul", ["distance_norm", "minus_inv_two_ls2"], ["scaled_distance"]
        ),
        helper.make_node("Exp", ["scaled_distance"], ["kernel"]),
        helper.make_node("MatMul", ["kernel", "weights"], ["coefficients"]),
        helper.make_node("MatMul", ["basis", "coefficients"], ["field_no_mean"]),
        helper.make_node("Add", ["field_no_mean", "pod_mean"], ["field_flat"]),
        helper.make_node("Reshape", ["field_flat", "field_shape"], [output_names[0]]),
    ])
    return helper.make_graph(
        nodes, "pod_rbf",
        [_value_info(name, dtype, [1]) for name in input_names],
        [_value_info(output_names[0], dtype, [int(basis.shape[0])])],
        [
            _initializer("mu_mean", mu_mean, dtype),
            _initializer("mu_std", mu_std, dtype),
            _initializer("centers", centers, dtype),
            _initializer("weights", weights, dtype),
            _initializer("basis", basis, dtype),
            _initializer("pod_mean", pod_mean, dtype),
            _initializer(
                "minus_inv_two_ls2",
                np.asarray(-1.0 / (2.0 * length_scale ** 2)), dtype,
            ),
            _initializer("reduce_axes", np.asarray([1], dtype=np.int64), "int64"),
            _initializer("field_shape", np.asarray([-1], dtype=np.int64), "int64"),
        ],
    )


def _scalar_graph(model: dict, npz: np.lib.npyio.NpzFile, dtype: str) -> Any:
    input_names = list(model["input_names"])
    output_names = list(model.get("output_names") or ["value"])
    if len(output_names) != 1:
        raise ValueError("scalar_response_surface ONNX export requires one output")
    exponents = np.asarray(npz["exponents"], dtype=float)
    coefficients = np.asarray(npz["coefficients"], dtype=float).reshape(-1, 1)
    mu_mean = np.asarray(npz["mu_mean"], dtype=float).reshape(1, -1)
    mu_std = np.asarray(npz["mu_std"], dtype=float).reshape(1, -1)
    nodes: list = []
    columns: list[str] = []
    for index, name in enumerate(input_names):
        shape = f"active_{index}_shape"
        column = f"active_{index}_2d"
        nodes.append(_constant(shape, np.asarray([-1, 1]), "int64"))
        nodes.append(helper.make_node("Reshape", [name, shape], [column]))
        columns.append(column)
    nodes.extend([
        helper.make_node("Concat", columns, ["active_raw"], axis=1),
        helper.make_node("Sub", ["active_raw", "mu_mean"], ["centered"]),
        helper.make_node("Div", ["centered", "mu_std"], ["standardized"]),
    ])
    monomials: list[str] = []
    for row in range(exponents.shape[0]):
        terms: list[str] = []
        for col in range(exponents.shape[1]):
            exponent = float(exponents[row, col])
            if exponent == 0.0:
                continue
            index_name = f"mono{row}_gather{col}"
            value_name = f"mono{row}_value{col}"
            unsqueeze_axes = f"mono{row}_axes{col}"
            power_name = f"mono{row}_power{col}"
            exponent_name = f"mono{row}_exponent{col}"
            nodes.append(_constant(
                index_name, np.asarray(col, dtype=np.int64), "int64"
            ))
            nodes.append(helper.make_node(
                "Gather", ["standardized", index_name], [value_name], axis=1
            ))
            nodes.append(_constant(
                unsqueeze_axes, np.asarray([1], dtype=np.int64), "int64"
            ))
            nodes.append(helper.make_node(
                "Unsqueeze", [value_name, unsqueeze_axes], [power_name + "_base"]
            ))
            nodes.append(_constant(
                exponent_name, np.asarray(exponent), dtype
            ))
            nodes.append(helper.make_node(
                "Pow", [power_name + "_base", exponent_name], [power_name]
            ))
            terms.append(power_name)
        if not terms:
            constant_name = f"mono{row}_one"
            nodes.append(_constant(constant_name, np.asarray([[1.0]]), dtype))
            monomial = constant_name
        else:
            monomial = terms[0]
            for position, term in enumerate(terms[1:], 1):
                target = (
                    f"mono{row}_product" if position == len(terms) - 1
                    else f"mono{row}_product{position}"
                )
                nodes.append(helper.make_node("Mul", [monomial, term], [target]))
                monomial = target
        monomials.append(monomial)
    if len(monomials) == 1:
        feature_name = monomials[0]
    else:
        feature_name = "monomial_features"
        nodes.append(helper.make_node("Concat", monomials, [feature_name], axis=1))
    nodes.extend([
        helper.make_node("MatMul", [feature_name, "coefficients"], ["scalar_raw"]),
        helper.make_node("Reshape", ["scalar_raw", "scalar_shape"], [output_names[0]]),
    ])
    return helper.make_graph(
        nodes, "scalar_response_surface",
        [_value_info(name, dtype, [1]) for name in input_names],
        [_value_info(output_names[0], dtype, [1])],
        [
            _initializer("mu_mean", mu_mean, dtype),
            _initializer("mu_std", mu_std, dtype),
            _initializer("coefficients", coefficients.reshape(-1, 1), dtype),
            _initializer("scalar_shape", np.asarray([-1], dtype=np.int64), "int64"),
        ],
    )


def _dmd_graph(model: dict, npz: np.lib.npyio.NpzFile, dtype: str) -> Any:
    input_names, output_names = list(model["input_names"]), list(model["output_names"])
    a_tilde = np.asarray(npz["A_tilde"])
    modes = np.asarray(npz["modes"])
    if np.iscomplexobj(a_tilde) or np.iscomplexobj(modes):
        raise ValueError(
            "dmd_operator ONNX export requires real A_tilde/modes; "
            "write the real block form from the Route C fit"
        )
    b = (
        np.asarray(npz["B"], dtype=float)
        if "B" in npz.files
        else np.zeros((a_tilde.shape[0], len(input_names)))
    )
    n_input, n_output, n_state = len(input_names), len(output_names), a_tilde.shape[0]
    if b.shape != (n_state, n_input):
        raise ValueError("DMDc B must have shape [state, input]")
    initializers = [
        _initializer("c_t", modes.T, dtype),
        _initializer("ad_t", a_tilde.T, dtype),
        _initializer("bd_t", b.T, dtype),
        _initializer("body_state_shape", np.asarray([1, n_state], dtype=np.int64), "int64"),
        _initializer("body_u_shape", np.asarray([1, n_input], dtype=np.int64), "int64"),
        _initializer("body_y_shape", np.asarray([-1], dtype=np.int64), "int64"),
        _initializer("body_next_shape", np.asarray([-1], dtype=np.int64), "int64"),
    ]
    nodes = [
        helper.make_node("Reshape", ["body_state", "body_state_shape"], ["body_state_row"]),
        helper.make_node("Reshape", ["body_u", "body_u_shape"], ["body_u_row"]),
        helper.make_node("MatMul", ["body_state_row", "c_t"], ["body_y_row"]),
        helper.make_node("Reshape", ["body_y_row", "body_y_shape"], ["body_y"]),
        helper.make_node("MatMul", ["body_state_row", "ad_t"], ["body_x_state"]),
        helper.make_node("MatMul", ["body_u_row", "bd_t"], ["body_x_input"]),
        helper.make_node("Add", ["body_x_state", "body_x_input"], ["body_next_row"]),
        helper.make_node("Reshape", ["body_next_row", "body_next_shape"], ["body_next"]),
    ]
    body = helper.make_graph(
        nodes, "dmd_body",
        [_value_info("body_state", dtype, [n_state]), _value_info("body_u", dtype, [n_input])],
        [_value_info("body_next", dtype, [n_state]), _value_info("body_y", dtype, [n_output])],
        initializers,
    )
    outer_nodes, u_sequence = _stack_sequence_nodes(input_names, "u")
    scan = helper.make_node(
        "Scan", ["initial_state", u_sequence], ["unused_state", "scan_y"], body=body,
        num_scan_inputs=1, scan_input_axes=[0], scan_output_axes=[0],
        scan_input_directions=[0], scan_output_directions=[0],
    )
    outer_nodes.append(scan)
    outer_nodes.extend(_scan_output_nodes("scan_y", output_names, "out"))
    return helper.make_graph(
        outer_nodes, "dmd_operator",
        [
            *[_value_info(name, dtype, ["sequence"]) for name in input_names],
            _value_info("initial_state", dtype, [n_state]),
        ],
        [_value_info(name, dtype, ["sequence"]) for name in output_names],
        [_initializer("initial_state", np.zeros(n_state), dtype)],
    )


def _linear_kernel_nodes(
    kernel_name: str, parameter_name: str, parameters: np.ndarray, output: str,
    dtype: str, prefix: str,
) -> list:
    """Linearly interpolate a [parameter, output] kernel at a scalar parameter."""
    nodes: list = []
    if parameters.size == 1:
        nodes.append(_constant(f"{prefix}_only", np.asarray(0, dtype=np.int64), "int64"))
        nodes.append(helper.make_node(
            "Gather", [kernel_name, f"{prefix}_only"], [output], axis=0
        ))
        return nodes
    nodes.extend([
        _constant(f"{prefix}_low", np.asarray(parameters[0], dtype=float), dtype),
        _constant(f"{prefix}_high", np.asarray(parameters[-1], dtype=float), dtype),
    ])
    nodes.append(helper.make_node(
        "Clip", [parameter_name, f"{prefix}_low", f"{prefix}_high"], [f"{prefix}_clipped"]
    ))
    nodes.extend([
        _constant(f"{prefix}_params", parameters.astype(float), dtype),
        _constant(f"{prefix}_params_tail", parameters[1:].astype(float), dtype),
    ])
    nodes.extend([
        helper.make_node(
            "GreaterOrEqual", [f"{prefix}_clipped", f"{prefix}_params_tail"], [f"{prefix}_ge"]
        ),
        helper.make_node("Cast", [f"{prefix}_ge"], [f"{prefix}_ge_i"], to=TensorProto.INT64),
        helper.make_node("ReduceSum", [f"{prefix}_ge_i"], [f"{prefix}_segment"], keepdims=0),
        _constant(
            f"{prefix}_segment_max", np.asarray(parameters.size - 2, dtype=np.int64), "int64"
        ),
        helper.make_node(
            "Min", [f"{prefix}_segment", f"{prefix}_segment_max"], [f"{prefix}_segment_lo"]
        ),
        _constant(f"{prefix}_one", np.asarray(1, dtype=np.int64), "int64"),
        helper.make_node(
            "Add", [f"{prefix}_segment_lo", f"{prefix}_one"], [f"{prefix}_segment_next"]
        ),
        helper.make_node(
            "Gather", [f"{prefix}_params", f"{prefix}_segment_lo"], [f"{prefix}_p_low"], axis=0
        ),
        helper.make_node(
            "Gather", [f"{prefix}_params", f"{prefix}_segment_next"], [f"{prefix}_p_high"], axis=0
        ),
        helper.make_node("Sub", [f"{prefix}_clipped", f"{prefix}_p_low"], [f"{prefix}_dp"]),
        helper.make_node("Sub", [f"{prefix}_p_high", f"{prefix}_p_low"], [f"{prefix}_width"]),
        helper.make_node("Div", [f"{prefix}_dp", f"{prefix}_width"], [f"{prefix}_t"]),
        _constant(f"{prefix}_scalar_one", np.asarray(1.0, dtype=float), dtype),
        helper.make_node(
            "Sub", [f"{prefix}_scalar_one", f"{prefix}_t"], [f"{prefix}_one_minus_t"]
        ),
        helper.make_node(
            "Gather", [kernel_name, f"{prefix}_segment_lo"], [f"{prefix}_k_low"], axis=0
        ),
        helper.make_node(
            "Gather", [kernel_name, f"{prefix}_segment_next"], [f"{prefix}_k_high"], axis=0
        ),
        helper.make_node("Mul", [f"{prefix}_k_low", f"{prefix}_one_minus_t"], [f"{prefix}_k_low_w"]),
        helper.make_node("Mul", [f"{prefix}_k_high", f"{prefix}_t"], [f"{prefix}_k_high_w"]),
        helper.make_node("Add", [f"{prefix}_k_low_w", f"{prefix}_k_high_w"], [output]),
    ])
    return nodes


def _schedule_nodes(
    schedule_time: str, schedule_value: str, u_sequence: str,
    dtype: str, package_dt: float, n_schedule: int,
) -> list:
    """Interpolate the scheduling signal on the uniform kernel-time grid."""
    if n_schedule <= 1:
        return [
            _constant("sched_index", np.asarray([0], dtype=np.int64), "int64"),
            helper.make_node(
                "Gather", [schedule_value, "sched_index"], ["sched_single"], axis=0
            ),
            _constant("sched_row_shape", np.asarray([1, 1], dtype=np.int64), "int64"),
            helper.make_node(
                "Reshape", ["sched_single", "sched_row_shape"], ["sched_single_row"]
            ),
            _constant("sched_one", np.asarray([1], dtype=np.int64), "int64"),
            _constant("sched_axis", np.asarray([0], dtype=np.int64), "int64"),
            helper.make_node("Shape", [u_sequence], ["sched_u_shape"]),
            helper.make_node(
                "Slice", ["sched_u_shape", "sched_axis", "sched_one", "sched_axis"],
                ["sched_steps"],
            ),
            helper.make_node(
                "Concat", ["sched_steps", "sched_one"], ["sched_expand_shape"], axis=0
            ),
            helper.make_node(
                "Expand", ["sched_single_row", "sched_expand_shape"], ["p_sequence"]
            ),
        ]
    return [
        helper.make_node("Shape", [u_sequence], ["sched_u_shape"]),
        _constant("sched_axis", np.asarray([0], dtype=np.int64), "int64"),
        helper.make_node(
            "Gather", ["sched_u_shape", "sched_axis"], ["sched_steps_1d"], axis=0
        ),
        helper.make_node(
            "Squeeze", ["sched_steps_1d", "sched_axis"], ["sched_steps_scalar"]
        ),
        _constant("sched_range_start", np.asarray(0, dtype=np.int64), "int64"),
        _constant("sched_range_delta", np.asarray(1, dtype=np.int64), "int64"),
        helper.make_node(
            "Range", ["sched_range_start", "sched_steps_scalar", "sched_range_delta"],
            ["sched_time_index"],
        ),
        helper.make_node(
            "Cast", ["sched_time_index"], ["sched_time_float"], to=_DTYPES[dtype]
        ),
        _constant("sched_dt", np.asarray(package_dt, dtype=float), dtype),
        helper.make_node("Mul", ["sched_time_float", "sched_dt"], ["sched_request_time"]),
        _constant("sched_slice_starts", np.asarray([1], dtype=np.int64), "int64"),
        _constant("sched_slice_ends", np.asarray([2**63 - 1], dtype=np.int64), "int64"),
        _constant("sched_slice_axes", np.asarray([0], dtype=np.int64), "int64"),
        helper.make_node(
            "Slice",
            [schedule_time, "sched_slice_starts", "sched_slice_ends", "sched_slice_axes"],
            ["sched_time_tail"],
        ),
        _constant("sched_unsqueeze_axis", np.asarray([1], dtype=np.int64), "int64"),
        helper.make_node(
            "Unsqueeze", ["sched_request_time", "sched_unsqueeze_axis"], ["sched_time_col"]
        ),
        helper.make_node(
            "GreaterOrEqual", ["sched_time_col", "sched_time_tail"], ["sched_ge"]
        ),
        helper.make_node("Cast", ["sched_ge"], ["sched_ge_i"], to=TensorProto.INT64),
        _constant("sched_reduce_axes", np.asarray([1], dtype=np.int64), "int64"),
        helper.make_node(
            "ReduceSum", ["sched_ge_i", "sched_reduce_axes"], ["sched_segment"], keepdims=0
        ),
        helper.make_node("Shape", [schedule_time], ["sched_count_shape"]),
        _constant("sched_squeeze_axis", np.asarray([0], dtype=np.int64), "int64"),
        helper.make_node(
            "Squeeze", ["sched_count_shape", "sched_squeeze_axis"], ["sched_count"]
        ),
        _constant("sched_two", np.asarray(2, dtype=np.int64), "int64"),
        helper.make_node("Sub", ["sched_count", "sched_two"], ["sched_lo_max"]),
        _constant("sched_zero_scalar", np.asarray(0, dtype=np.int64), "int64"),
        helper.make_node("Max", ["sched_segment", "sched_zero_scalar"], ["sched_nonneg"]),
        helper.make_node("Min", ["sched_nonneg", "sched_lo_max"], ["sched_lo"]),
        _constant("sched_one_scalar", np.asarray(1, dtype=np.int64), "int64"),
        helper.make_node("Add", ["sched_lo", "sched_one_scalar"], ["sched_hi"]),
        helper.make_node(
            "Gather", [schedule_time, "sched_lo"], ["sched_time_lo"], axis=0
        ),
        helper.make_node(
            "Gather", [schedule_time, "sched_hi"], ["sched_time_hi"], axis=0
        ),
        helper.make_node(
            "Gather", [schedule_value, "sched_lo"], ["sched_value_lo"], axis=0
        ),
        helper.make_node(
            "Gather", [schedule_value, "sched_hi"], ["sched_value_hi"], axis=0
        ),
        helper.make_node("Sub", ["sched_request_time", "sched_time_lo"], ["sched_dp"]),
        helper.make_node("Sub", ["sched_time_hi", "sched_time_lo"], ["sched_width"]),
        helper.make_node("Div", ["sched_dp", "sched_width"], ["sched_t_raw"]),
        _constant("sched_t_low", np.asarray(0.0, dtype=float), dtype),
        _constant("sched_t_high", np.asarray(1.0, dtype=float), dtype),
        helper.make_node(
            "Clip", ["sched_t_raw", "sched_t_low", "sched_t_high"], ["sched_t"]
        ),
        _constant("sched_scalar_one", np.asarray(1.0, dtype=float), dtype),
        helper.make_node(
            "Sub", ["sched_scalar_one", "sched_t"], ["sched_one_minus_t"]
        ),
        helper.make_node(
            "Mul", ["sched_value_lo", "sched_one_minus_t"], ["sched_low_weighted"]
        ),
        helper.make_node("Mul", ["sched_value_hi", "sched_t"], ["sched_high_weighted"]),
        helper.make_node(
            "Add", ["sched_low_weighted", "sched_high_weighted"], ["sched_p"]
        ),
        _constant("sched_p_axis", np.asarray([1], dtype=np.int64), "int64"),
        helper.make_node("Unsqueeze", ["sched_p", "sched_p_axis"], ["p_sequence"]),
    ]


def _lpv_graph(model: dict, npz: np.lib.npyio.NpzFile, dtype: str) -> Any:
    input_names = list(model["input_names"])
    output_names = list(model["output_names"])
    parameters = np.asarray(npz["parameters"], dtype=float).reshape(-1)
    horizon = int((model.get("domain_guard") or {}).get("kernel_steps") or 0)
    if horizon <= 0:
        raise ValueError("LPV ONNX export requires a positive kernel_steps value")
    all_keys = list(model["kernel_keys"])
    n_input, n_output = len(input_names), len(output_names)
    kernel_arrays = []
    for input_name in input_names:
        keys = _ordered_kernel_keys(input_name, parameters, all_keys)
        stack = np.stack([
            np.asarray(npz[key], dtype=float).reshape(horizon, -1)[:, :n_output]
            for key in keys
        ], axis=0)
        if stack.shape != (parameters.size, horizon, n_output):
            raise ValueError(f"LPV kernel shape mismatch for {input_name!r}: {stack.shape}")
        kernel_arrays.append(stack)
    kernel_stack = np.stack(kernel_arrays, axis=1)
    package_time = np.asarray(npz["time"], dtype=float)
    package_dt = float(package_time[1] - package_time[0]) if package_time.size > 1 else 1.0
    initializers = [
        _initializer("kernel_stack", kernel_stack, dtype),
        _initializer("body_split_sizes", np.asarray([n_input, 1], dtype=np.int64), "int64"),
        _initializer("body_slice_starts", np.asarray([0], dtype=np.int64), "int64"),
        _initializer("body_slice_ends", np.asarray([horizon - 1], dtype=np.int64), "int64"),
        _initializer("body_slice_axes", np.asarray([0], dtype=np.int64), "int64"),
        _initializer("body_dt", np.asarray(package_dt, dtype=float), dtype),
        _initializer("body_u_shape", np.asarray([1, n_input], dtype=np.int64), "int64"),
        _initializer("body_p_shape", np.asarray([1, 1], dtype=np.int64), "int64"),
        _initializer("squeeze_scalar_axes", np.asarray([0, 1], dtype=np.int64), "int64"),
        _initializer("squeeze_kernel_axes", np.asarray([1, 2], dtype=np.int64), "int64"),
    ]
    nodes: list = [
        helper.make_node("Reshape", ["body_u", "body_u_shape"], ["body_u_row"]),
        helper.make_node("Reshape", ["body_p", "body_p_shape"], ["body_p_row"]),
        helper.make_node(
            "Slice",
            ["body_state", "body_slice_starts", "body_slice_ends", "body_slice_axes"],
            ["body_old"],
        ),
        helper.make_node("Concat", ["body_u_row", "body_p_row"], ["body_current"], axis=1),
        helper.make_node("Concat", ["body_current", "body_old"], ["body_next"], axis=0),
        helper.make_node(
            "Split", ["body_next", "body_split_sizes"], ["body_u_hist", "body_p_hist"], axis=1
        ),
    ]
    lag_contributions = []
    for lag in range(horizon):
        prefix = f"lag_{lag}"
        nodes.append(_constant(f"{prefix}_index", np.asarray([lag], dtype=np.int64), "int64"))
        nodes.extend([
            helper.make_node("Gather", ["body_u_hist", f"{prefix}_index"], [f"{prefix}_u"], axis=0),
            helper.make_node(
                "Gather", ["body_p_hist", f"{prefix}_index"], [f"{prefix}_p_2d"], axis=0
            ),
            helper.make_node(
                "Squeeze", [f"{prefix}_p_2d", "squeeze_scalar_axes"], [f"{prefix}_p"]
            ),
            helper.make_node(
                "Gather", ["kernel_stack", f"{prefix}_index"], [f"{prefix}_kernels"], axis=2
            ),
        ])
        input_contributions = []
        for input_index, input_name in enumerate(input_names):
            sub = f"{prefix}_in{input_index}"
            nodes.append(_constant(f"{sub}_index", np.asarray([input_index], dtype=np.int64), "int64"))
            nodes.extend([
                helper.make_node(
                    "Gather", [f"{prefix}_kernels", f"{sub}_index"], [f"{sub}_kernel_4d"], axis=1
                ),
                helper.make_node(
                    "Squeeze", [f"{sub}_kernel_4d", "squeeze_kernel_axes"], [f"{sub}_kernel"]
                ),
                helper.make_node(
                    "Gather", [f"{prefix}_u", f"{sub}_index"], [f"{sub}_value_2d"], axis=1
                ),
                helper.make_node(
                    "Squeeze", [f"{sub}_value_2d", "squeeze_scalar_axes"], [f"{sub}_value"]
                ),
            ])
            nodes.extend(_linear_kernel_nodes(
                f"{sub}_kernel", f"{prefix}_p", parameters, f"{sub}_interp", dtype, sub
            ))
            nodes.append(helper.make_node(
                "Mul", [f"{sub}_interp", f"{sub}_value"], [f"{sub}_weighted"]
            ))
            input_contributions.append(f"{sub}_weighted")
        lag_output = f"{prefix}_sum"
        if len(input_contributions) == 1:
            nodes.append(helper.make_node("Identity", [input_contributions[0]], [lag_output]))
        else:
            nodes.append(helper.make_node("Sum", input_contributions, [lag_output]))
        nodes.append(helper.make_node("Mul", [lag_output, "body_dt"], [f"{prefix}_scaled"]))
        lag_contributions.append(f"{prefix}_scaled")
    if len(lag_contributions) == 1:
        nodes.append(helper.make_node("Identity", [lag_contributions[0]], ["body_y"]))
    else:
        nodes.append(helper.make_node("Sum", lag_contributions, ["body_y"]))
    body = helper.make_graph(
        nodes, "lpv_body",
        [
            _value_info("body_state", dtype, [horizon, n_input + 1]),
            _value_info("body_u", dtype, [n_input]),
            _value_info("body_p", dtype, [1]),
        ],
        [
            _value_info("body_next", dtype, [horizon, n_input + 1]),
            _value_info("body_y", dtype, [n_output]),
        ],
        initializers,
    )
    outer_nodes, u_sequence = _stack_sequence_nodes(input_names, "u")
    outer_nodes.extend(_schedule_nodes(
        "schedule_time", "schedule_value", u_sequence, dtype, package_dt,
        int(np.asarray(npz["schedule_time"], dtype=float).size),
    ))
    scan = helper.make_node(
        "Scan", ["initial_state", u_sequence, "p_sequence"], ["unused_state", "scan_y"],
        body=body, num_scan_inputs=2, scan_input_axes=[0, 0], scan_output_axes=[0],
        scan_input_directions=[0, 0], scan_output_directions=[0],
    )
    outer_nodes.append(scan)
    outer_nodes.extend(_scan_output_nodes("scan_y", output_names, "out"))
    return helper.make_graph(
        outer_nodes, "causal_lpv_convolution",
        [
            *[_value_info(name, dtype, ["sequence"]) for name in input_names],
            _value_info("schedule_time", dtype, ["sequence"]),
            _value_info("schedule_value", dtype, ["sequence"]),
        ],
        [_value_info(name, dtype, ["sequence"]) for name in output_names],
        [_initializer("initial_state", np.zeros((horizon, n_input + 1)), dtype)],
    )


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
    if model_type == "dmd_operator":
        initial = request.get("initial_state")
        if initial is None:
            initial = np.zeros(int(model.get("order", 0)))
        result["initial_state"] = np.asarray(initial, dtype=dtype)
    if model_type == "causal_lpv_convolution":
        result["schedule_time"] = np.asarray(request["schedule_time"], dtype=dtype)
        result["schedule_value"] = np.asarray(request["schedule_value"], dtype=dtype)
    return result


def _onnx_output_array(
    outputs: list[np.ndarray], model: dict,
) -> np.ndarray:
    if model["model_type"] in (
        "affine_field_basis", "pod_rbf", "scalar_response_surface"
    ):
        return np.concatenate([
            np.asarray(item).reshape(1, -1) for item in outputs
        ], axis=1).reshape(-1)
    return np.column_stack([np.asarray(item) for item in outputs])


def _validate_onnx(
    model_path: Path, model: dict,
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
    interpolation = "linear" if model["model_type"] == "causal_lpv_convolution" else "pchip"
    for request in probe_requests(model, npz):
        reference = reference_unguarded(model, npz, request, interpolation)
        names = output_names(model)
        expected = reference_array(reference, names)
        feed = _onnx_inputs(model, request, dtype_name)
        candidate = _onnx_output_array(session.run(names, feed), model)
        row = {"request_kind": request["request_kind"], **metrics(expected, candidate)}
        if interpolation == "linear":
            pchip = reference_unguarded(model, npz, request, "pchip")
            row["pchip_divergence"] = metrics(reference_array(pchip, names), expected)
        rows.append(row)
    worst_rel = max((item["rel_L2"] for item in rows), default=1.0)
    parameters = (
        np.asarray(npz["parameters"], dtype=float)
        if "parameters" in npz.files else None
    )
    reason, warning = interpolation_gate(parameters, rows)
    return {
        "status": "unverified" if reason else "ok",
        "requests": len(rows),
        "request_kinds": [row["request_kind"] for row in rows],
        "rows": rows,
        "max_rel_L2": worst_rel,
        "threshold": threshold,
        "threshold_pass": bool(worst_rel <= threshold and not reason),
        "interpolation": interpolation,
        "reference_interpolation": "pchip",
        **({"reason": reason} if reason else {}),
        **({"warning": warning} if warning else {}),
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
            validation = _validate_onnx(model_path, model, npz, onnx_dtype)
        except Exception as exc:
            validation = {"status": "unverified", "reason": f"roundtrip failed: {exc}"}
    verified = (
        validation.get("status") == "ok"
        and validation.get("threshold_pass") is True
    )
    return {
        "status": "ok" if verified else "unverified",
        "file": str(model_path),
        "sha256": sha256(model_path),
        "opset": 18,
        "ir_version": proto.ir_version,
        "dtype": onnx_dtype,
        "validation": validation,
        "applicability_guard": "not_embedded",
        "model_type": model_type,
        "batching": "none",
    }


_BUILDERS = {
    "affine_field_basis": _static_graph,
    "pod_rbf": _pod_rbf_graph,
    "polynomial_narx": _dynamic_graph,
    "continuous_lti_state_space": _lti_graph,
    "causal_lpv_convolution": _lpv_graph,
    "dmd_operator": _dmd_graph,
    "scalar_response_surface": _scalar_graph,
}
