"""Export deterministic ROM fit results to deployable open-source artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _model_kind(result: dict) -> str:
    if "channels" in result:
        return "lti"
    if "selected_model" in result or "quadratic_narx" in result:
        return "dynamic"
    if "state_space_lpv" in result or "causal_lpv" in result:
        return "lpv"
    raise ValueError("cannot infer model kind; expected LTI, Dynamic ROM, or LPV result")


def _list_literal(values) -> str:
    return "[" + ",".join(f"{float(value):.16g}" for value in values) + "]"


def _matrix_literal(matrix) -> str:
    return "[" + ",".join(_list_literal(row) for row in matrix) + "]"


def modelica_lti_source(a, b, c, d) -> str:
    """Modelica block text for ``der(x) = A*x + B*u; y = C*x + D*u``."""
    n_state, n_input, n_output = len(a), len(b[0]) if len(b) else 0, len(c)
    return "\n".join([
        "model LTI_ROM",
        "  parameter Integer nx = " + str(n_state) + ";",
        "  parameter Integer nu = " + str(n_input) + ";",
        "  parameter Integer ny = " + str(n_output) + ";",
        "  input Real u[nu];",
        "  output Real y[ny];",
        "  Real x[nx](start = zeros(nx));",
        "  parameter Real A[nx,nx] = " + _matrix_literal(a) + ";",
        "  parameter Real B[nx,nu] = " + _matrix_literal(b) + ";",
        "  parameter Real C[ny,nx] = " + _matrix_literal(c) + ";",
        "  parameter Real D[ny,nu] = " + _matrix_literal(d) + ";",
        "equation",
        "  der(x) = A*x + B*u;",
        "  y = C*x + D*u;",
        "end LTI_ROM;",
    ])


def export_lti(result: dict, output_dir: Path) -> dict:
    channels = result["channels"]
    inputs = result["inputs"]
    outputs = result["outputs"]
    states = []
    rows = []
    for input_index, input_name in enumerate(inputs):
        for output_index, output_name in enumerate(outputs):
            channel = next(item for item in channels
                           if item["input"] == input_name and item["output"] == output_name)
            for tau_index, tau in enumerate(channel["tau_s"]):
                states.append(f"{input_name}_to_{output_name}_mode{tau_index}")
                rows.append({
                    "state": states[-1],
                    "input_index": input_index,
                    "output_index": output_index,
                    "tau": float(tau),
                    "gain": float(channel["coefficients_delta_K"][tau_index])
                    if channel["selected_order"] else 0.0,
                    "time": channel.get("time", []),
                    "step_response": channel.get("prediction", []),
                })
    n_state = len(rows)
    n_input = len(inputs)
    n_output = len(outputs)
    a = np.zeros((n_state, n_state))
    b = np.zeros((n_state, n_input))
    c = np.zeros((n_output, n_state))
    for index, row in enumerate(rows):
        a[index, index] = -1.0 / row["tau"]
        b[index, row["input_index"]] = 1.0 / row["tau"]
        c[row["output_index"], index] = row["gain"]
    d = np.zeros((n_output, n_input))
    np.savez_compressed(
        output_dir / "lti_model.npz",
        A=a, B=b, C=c, D=d,
        states=np.asarray(states), inputs=np.asarray(inputs),
        outputs=np.asarray(outputs), rows=json.dumps(rows),
    )
    # Verify that the continuous state-space reproduces the identified step basis.
    dt = 0.01 * min(row["tau"] for row in rows)
    steps = int(4.0 * max(row["tau"] for row in rows) / dt) + 1
    x: np.ndarray = np.zeros(n_state)
    simulated = np.zeros((steps, n_output))
    times = np.arange(steps) * dt
    u = np.ones(n_input)
    try:
        from .surrogate_inference import discretize_zoh
    except ImportError:
        from surrogate_inference import discretize_zoh  # type: ignore[no-redef]

    ad, bd = discretize_zoh(a, b, dt)
    for step_index, time_value in enumerate(times):
        simulated[step_index] = c @ x + d @ u
        x = ad @ x + bd @ u
    max_error = 0.0
    for row in rows:
        prediction = np.interp(row["time"], times, simulated[:, row["output_index"]])
        truth = np.asarray(row.get("prediction") or [])
        if len(truth) == len(prediction):
            max_error = max(max_error, float(np.max(np.abs(prediction - truth))))
    np.savez_compressed(
        output_dir / "lti_step_response_verification.npz",
        time=times, response=simulated, max_error=max_error,
    )
    (output_dir / "LTI_ROM.mo").write_text(
        modelica_lti_source(a, b, c, d), encoding="utf8",
    )
    return {"format": ["npz", "modelica"], "states": n_state, "step_response_max_error": max_error}


def export_dynamic(result: dict, output_dir: Path) -> dict:
    narx = result.get("selected_model") or result["quadratic_narx"]
    if not narx.get("deployable", False):
        raise ValueError(
            "Dynamic ROM rollout is divergent or non-finite; refusing to export a deployable artifact"
        )
    package = {
        "model_type": "polynomial_narx",
        "output_names": result["output_names"],
        "input_names": result["input_names"],
        "input_ranges": result.get("input_ranges"),
        "output_ranges": result.get("output_ranges"),
        **narx["parameters"],
        "deployable": narx.get("deployable", False),
        "selection": narx.get("selection"),
    }
    (output_dir / "narx_model.json").write_text(
        json.dumps(package, indent=2, allow_nan=False), encoding="utf8")
    np.savez_compressed(
        output_dir / "narx_model.npz",
        coefficients=np.asarray(narx["parameters"]["coefficients"], dtype=float),
        intercept=np.asarray(narx["parameters"]["intercept"], dtype=float),
        mean=np.asarray(narx["parameters"]["mean"], dtype=float),
        scale=np.asarray(narx["parameters"]["scale"], dtype=float),
        feature_names=np.asarray(narx["parameters"]["feature_names"]),
    )
    return {"format": ["json", "npz"], "outputs": len(result["output_names"])}


def export_lpv(result: dict, output_dir: Path) -> dict:
    model = result.get("state_space_lpv") or result.get("causal_lpv")
    if not model:
        raise ValueError("LPV result has no state_space_lpv or causal_lpv payload")
    model_type = "local_state_space_lpv" if result.get("state_space_lpv") else "causal_lpv_convolution"
    arrays = {
        "time": np.asarray(model["validation_time"], dtype=float),
        "prediction": np.asarray(model["prediction"], dtype=float),
        "schedule_time": np.asarray(model["schedule_time"], dtype=float),
        "schedule_value": np.asarray(model["schedule_value"], dtype=float),
        "parameters": np.asarray(model["parameters"], dtype=float),
        "inputs": np.asarray(model["inputs"]),
        "outputs": np.asarray(model["outputs"]),
    }
    if result.get("state_space_lpv"):
        arrays["prediction_absolute"] = np.asarray(model["prediction_absolute"], dtype=float)
        local = model["local_model_parameters"]
        parameters = sorted(local, key=float)
        arrays["local_A"] = np.stack([np.asarray(local[key]["A"]) for key in parameters])
        arrays["local_B"] = np.stack([np.asarray(local[key]["B"]) for key in parameters])
        arrays["local_C"] = np.stack([np.asarray(local[key]["C"]) for key in parameters])
        arrays["local_D"] = np.stack([np.asarray(local[key]["D"]) for key in parameters])
        arrays["local_parameters"] = np.asarray([float(key) for key in parameters])
        arrays["states"] = np.asarray(local[parameters[0]]["states"])
    np.savez_compressed(output_dir / "lpv_model.npz", **arrays)  # type: ignore[arg-type]
    package = {
        "model_type": model_type,
        "parameter_interpolation": "PCHIP",
        "inputs": model["inputs"],
        "outputs": model["outputs"],
        "parameters": model["parameters"],
        "usage": (
            "Load lpv_model.npz; interpolate local A/B/C/D over p(t), discretize at dt, and roll out."
            if model_type == "local_state_space_lpv"
            else "Load lpv_model.npz and interpolate local impulse samples over p(t)."
        ),
    }
    if result.get("reference_comparison"):
        package["reference_comparison"] = result["reference_comparison"]
    (output_dir / "lpv_model.json").write_text(
        json.dumps(package, indent=2, allow_nan=False), encoding="utf8")
    return {
        "format": ["npz", "json"], "model_type": model_type,
        "steps": len(model["validation_time"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--result", required=True, type=Path)
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--kind", choices=("auto", "lti", "dynamic", "lpv"), default="auto")
    args = ap.parse_args()
    result = json.loads(args.result.read_text(encoding="utf-8-sig"))
    kind = args.kind if args.kind != "auto" else _model_kind(result)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if kind == "lti":
        detail = export_lti(result, args.output_dir)
    elif kind == "dynamic":
        detail = export_dynamic(result, args.output_dir)
    else:
        detail = export_lpv(result, args.output_dir)
    print(json.dumps({"kind": kind, "output_dir": str(args.output_dir), **detail}, allow_nan=False))


if __name__ == "__main__":
    main()
