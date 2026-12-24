"""Synthetic fixtures for the G1 smoke tests - no real CAE data required.

    python cae_surrogate_advisor/scripts/tests/make_fixtures.py <outdir>

Builds five tiny datasets (fixed mesh) plus one geometry-varying dataset:

  linear     exact affine map (U3 + S6 + von Mises, masked)
  nonlinear  same layout with a mu_i * mu_j cross term
  constant   every case carries the same input vector  -> verdict N/A
  underdet   fewer train cases than coefficients       -> verdict N/A
  geometry   per-case meshes (different node counts), loads_json inputs

The first test case of the linear fixture is forced to carry a negative
input so the predictor's signed-value handling is exercised.
"""
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pyvista as pv


def _grid():
    x = np.linspace(0.0, 1.0, 8)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    return pv.StructuredGrid(X, Y, Z).cast_to_unstructured_grid()


def build_fixed(root, nonlinear=False, constant=False, n_train=12, n_test=5, seed=0):
    """Fixed-mesh dataset: samples/<sid>/fields.vtu + loads.json + manifest."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    grid = _grid()
    n = grid.n_points
    u0 = rng.normal(size=(n, 3))
    s0 = rng.normal(size=(n, 6)) * 100.0
    ub = rng.normal(size=(3, n, 3))
    sb = rng.normal(size=(3, n, 6)) * 50.0
    mask = rng.random(n) > 0.1
    rows = []
    for i in range(n_train + n_test):
        sid = f"case{i:03d}"
        split = "train" if i < n_train else "test"
        if constant:
            mu = np.full(3, 2.0)
        else:
            mu = rng.normal(size=3) * np.array([1e5, 30.0, 0.4])
            if i == n_train:                      # first test case: signed input
                mu[0] = -abs(mu[0]) - 1e4
        u = u0 + np.tensordot(mu, ub, axes=1)
        s = s0 + np.tensordot(mu, sb, axes=1)
        if nonlinear:
            u = u + 0.7 * mu[0] * mu[1] * ub[0]
            s = s + 40.0 * mu[0] * mu[1] * sb[1]
        d = root / "samples" / sid
        d.mkdir(parents=True, exist_ok=True)
        g = grid.copy()
        g.point_data["U_m"] = u
        g.point_data["S_Pa"] = s
        g.point_data["far_field_mask"] = mask
        g.save(str(d / "fields.vtu"))
        (d / "loads.json").write_text(json.dumps(
            {"sample_id": sid, "split": split,
             "q4_N": [float(v) for v in mu]}), encoding="utf8")
        rows.append({"sample_id": sid, "split": split})
    (root / "manifest.json").write_text(json.dumps({"samples": rows}), encoding="utf8")
    cfg = {
        "data_root": str(root),
        "manifest": "manifest.json",
        "split_key": "split",
        "cases": {"pattern": "samples/{sid}/fields.vtu"},
        "inputs": {"type": "loads_json", "key": "q4_N"},
        "field_arrays": ["U_m", "S_Pa"],
        "mask_array": "far_field_mask",
        "affine": True,
        "derived": [{"name": "von_mises", "type": "von_mises", "from": "S_Pa",
                     "order": ["xx", "yy", "zz", "xy", "yz", "xz"]}],
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf8")
    return root


def build_geometry(root, n_train=10, n_test=4, seed=1, input_style="key"):
    """Geometry-varying dataset: <split>/<sid>.vtp with different node counts.

    ``input_style="keys"`` writes one scalar per input in loads.json and uses
    the ``keys`` list form of the loads_json reader; the default keeps the
    single ``key`` form returning a list.
    """
    root = Path(root)
    rng = np.random.default_rng(seed)
    (root / "train").mkdir(parents=True, exist_ok=True)
    (root / "test").mkdir(parents=True, exist_ok=True)

    def write_case(sid, mu, split):
        n = int(rng.integers(300, 500))
        pts = rng.random((n, 3)) * np.array([1.0, 0.5, 0.25])
        u = (mu[0] + 0.3 * mu[0] * mu[1]) * rng.normal(size=(n, 3))
        p = (mu[1] ** 2) * rng.normal(size=n) * 10.0
        g = pv.PolyData(pts)
        g.point_data["U"] = u
        g.point_data["p"] = p
        g.save(str(root / split / f"{sid}.vtp"))
        d = root / "samples" / sid
        d.mkdir(parents=True, exist_ok=True)
        loads: dict
        if input_style == "keys":
            loads = {"mach": float(mu[0]), "alpha_deg": float(mu[1])}
        else:
            loads = {"q4_N": [float(mu[0]), float(mu[1])]}
        (d / "loads.json").write_text(json.dumps(loads), encoding="utf8")

    for i in range(n_train):
        write_case(f"g{i:03d}", rng.normal(size=2), "train")
    for i in range(n_test):
        write_case(f"h{i:03d}", rng.normal(size=2), "test")

    cfg = {
        "data_root": str(root),
        "splits": {"train": {"pattern": "train/{sid}.vtp"},
                   "test": {"pattern": "test/{sid}.vtp"}},
        "inputs": (
            {"type": "loads_json", "keys": ["mach", "alpha_deg"]}
            if input_style == "keys"
            else {"type": "loads_json", "key": "q4_N"}
        ),
        "field_arrays": ["U", "p"],
        "affine": True,
        "ref_stride": 3,
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf8")
    return root


def build_route_b_field(root, n_train=24, n_val=8, n_points=6, seed=25):
    """Point-major field layout for Route B.

    samples.npz + ports.json declare two fields (scalar pressure, 3-component
    wall shear stress).  The parameter map is a Gaussian-kernel combination
    so the Route B RBF can represent it exactly (the per-field block is then
    checked at ONNX tolerance).  A stale outputs.json with only two names is
    written on purpose: it cannot name 4*n_points columns, so the loader must
    fall back to the ports.json field declaration instead of raising.  A
    reference mesh (the build_field_dataset.py contract) is written so the
    Route B package can be checked for shipping it.
    """
    rng = np.random.default_rng(seed)
    mu_train = rng.uniform(-1.0, 1.0, size=(n_train, 2))
    mu_val = rng.uniform(-1.0, 1.0, size=(n_val, 2))
    mean = mu_train.mean(axis=0)
    scale = np.where(mu_train.std(axis=0) > 1e-12, mu_train.std(axis=0), 1.0)
    z_train = (mu_train - mean) / scale
    z_val = (mu_val - mean) / scale

    def kernel(left, right):
        d2 = (
            np.sum(left * left, axis=1)[:, None]
            + np.sum(right * right, axis=1)[None, :]
            - 2.0 * left @ right.T
        )
        return np.exp(-np.maximum(d2, 0.0) / 2.0)

    projection = rng.normal(size=(4 * n_points, 3))
    coefficients = rng.normal(size=(n_train, 3))
    y_train = (kernel(z_train, z_train) @ coefficients) @ projection.T
    y_val = (kernel(z_val, z_train) @ coefficients) @ projection.T

    root = Path(root)
    raw_points = rng.random((n_points, 3)) * np.array([2.0, 1.0, 0.5]) + 1.5
    span = raw_points.max(axis=0) - raw_points.min(axis=0)
    norm_points = (raw_points - raw_points.min(axis=0)) / span
    for split, mu in (("train", mu_train), ("validation", mu_val)):
        target = root / split
        target.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            target / "samples.npz", mu=mu,
            y=y_train if split == "train" else y_val,
        )
    np.savez_compressed(
        root / "reference_mesh.npz", points=norm_points, points_raw=raw_points)
    ports = {
        "fields": ["Pressure (Pa)", "Wall Shear Stress (N/m2)"],
        "field_sizes": [1, 3],
        "n_points": n_points,
        "layout": "snapshot",
        "reference_mesh": {
            "file": "reference_mesh.npz",
            "n_points": n_points,
            "coordinates": "bbox_normalized",
            "raw_coordinates": "points_raw (physical, same row order)",
            "source_case": "fixture",
            "connectivity": "not_available",
        },
    }
    (root / "ports.json").write_text(json.dumps(ports), encoding="utf8")
    (root / "inputs.json").write_text(
        json.dumps({"names": ["mach", "alpha"]}), encoding="utf8")
    (root / "outputs.json").write_text(
        json.dumps({"names": ["pressure", "wss"]}), encoding="utf8")
    return root


def build_scalar(root, nonlinear=False, constant=False, zero_row=False,
                 n_train=40, n_test=12, seed=5):
    """Simcenter-style scalar XY table: 3 inputs, 2 outputs, T/V files."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    b0 = np.array([1.0, -2.0])
    b = np.array([[1.0, 0.5], [-0.7, 1.2], [0.3, -0.4]])
    x_zero = -b0 @ np.linalg.pinv(b)      # exact zero-output input point

    def rows(n):
        out = []
        for i in range(n):
            if zero_row and i == 0:
                out.append([*x_zero, 0.0, 0.0])
                continue
            x = np.full(3, [0.5, -1.0, 2.0]) if constant else rng.normal(size=3)
            y = b0 + x @ b
            if nonlinear:
                y = y + np.array([0.8 * x[0] * x[1], 0.5 * x[1] * x[2]])
            out.append([*x, *y])
        return out

    header = ("# Table format: XY\n# x1\n# x2\n# x3\n# y1\n# y2\n")
    for name, n in (("scalar_T.data", n_train), ("scalar_V.data", n_test)):
        body = "\n".join("  " + "  ".join(f"{v:.9e}" for v in r) for r in rows(n))
        (root / name).write_text(header + body + "\n", encoding="utf8")

    cfg = {
        "files": {"train": str(root / "scalar_T.data"),
                  "validation": str(root / "scalar_V.data")},
        "input_columns": ["x1", "x2", "x3"],
        "output_columns": ["y1", "y2"],
        "affine": True,
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf8")
    return root


def build_parametric_series(root, n_cases=3, seed=14):
    """CRM-style layout: per-sample params/QOI JSON plus a surface VTP."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    for index in range(n_cases):
        sample = root / f"sample_{index:06d}"
        sample.mkdir(parents=True, exist_ok=True)
        mu = rng.normal(size=2)
        n = int(rng.integers(40, 80))
        pts = rng.random((n, 3)) * np.array([1.0, 0.2, 0.1])
        g = pv.PolyData(pts)
        g.point_data["Cp"] = (mu[0] + 0.5 * mu[1]) * rng.normal(size=n)
        g.save(str(sample / "merged_surfaces.vtp"))
        (sample / "params.json").write_text(json.dumps(
            {"alpha": float(mu[0]), "AR": float(mu[1])}), encoding="utf8")
        (sample / "forces.json").write_text(json.dumps({
            "Cd": float(0.01 + 0.002 * mu[0] ** 2),
            "Cl": float(0.1 + 0.05 * mu[1]),
        }), encoding="utf8")
    return root


def build_scalar_csv(root, n=60, seed=12):
    """UTF-8 BOM CSV with a config-relative path and fixed row split."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    y = np.column_stack([
        1.0 + x @ np.array([0.5, -1.2, 0.8]),
        -2.0 + x @ np.array([1.1, 0.4, -0.3]),
    ])
    lines = ["x1,x2,x3,y1,y2"]
    for row in np.column_stack([x, y]):
        lines.append(",".join(f"{value:.12e}" for value in row))
    (root / "scalar.csv").write_text(
        "\n".join(lines) + "\n", encoding="utf-8-sig")
    cfg = {
        "file": "scalar.csv",
        "split": {"method": "fraction", "train_fraction": 0.75},
        "input_columns": ["x1", "x2", "x3"],
        "output_columns": ["y1", "y2"],
        "affine": True,
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf8")
    return root


def build_scalar_csv_id(root, n=40, seed=13):
    """CSV whose first column is a non-numeric sample identifier."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    y = 0.7 + x @ np.array([1.3, -0.6])
    lines = ["sample_id,x1,x2,y"]
    for index, row in enumerate(np.column_stack([x, y])):
        lines.append(
            f"case_{index:03d}," + ",".join(f"{value:.12e}" for value in row)
        )
    (root / "scalar_id.csv").write_text(
        "\n".join(lines) + "\n", encoding="utf8")
    cfg = {
        "file": "scalar_id.csv",
        "split": {"method": "fraction", "train_fraction": 0.75},
        "input_columns": ["x1", "x2"],
        "output_columns": ["y"],
        "affine": True,
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf8")
    return root


def build_route_c_arx(root, n=80):
    """One output driven by two inputs through a known first-order ARX."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    t = np.arange(n, dtype=float)
    u1 = np.sin(t / 6.0)
    u2 = np.cos(t / 9.0)
    y = np.zeros(n, dtype=float)
    y[0] = 1.0
    for i in range(1, n):
        y[i] = 0.7 * y[i - 1] + 0.2 * u1[i - 1] + 0.3 * u2[i - 1] + 0.1
    data = np.column_stack([t, u1, u2, y])
    np.savetxt(
        root / "arx.csv",
        data,
        delimiter=",",
        header="time,u1,u2,y",
        comments="",
    )
    return root


def build_static_rom(root, n=20, n_points=12, seed=8):
    """Ansys Static ROM layout: Snapshots/*.bin + doe.csv + settings.json."""
    root = Path(root)
    (root / "Snapshots").mkdir(parents=True, exist_ok=True)
    (root / "roms").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=(n_points, 3))
    pressure = np.linspace(1.0, 200.0, n)
    doe = ["U;Pressure Magnitude"]
    for i, p in enumerate(pressure):
        payload = (p * direction).reshape(-1)
        header = np.asarray([payload.size], dtype="<u8").tobytes()
        (root / "Snapshots" / f"snapshot_{i+1}.bin").write_bytes(
            header + payload.astype("<f8").tobytes())
        doe.append(f"snapshot_{i+1}.bin;{p}")
    (root / "doe.csv").write_text("\n".join(doe) + "\n", encoding="utf8")
    (root / "settings.json").write_text(
        '{"name": "Deformation", "location": "Nodal", "unit": "mm", "dimensionality": [3]}',
        encoding="utf8")
    rom_hdr = json.dumps({
        "name": "myROM",
        "nbSvdModes": 1,
        "vectorSize": n_points * 3,
        "nbParameter": 1,
        "sbrelErr": 1e-13,
        "sbMaxAbsErr": 1e-14,
        "svdLearnSnapshots": list(range(0, n, 2)),
        # vendor per-snapshot errors on the held-out half (odd indices)
        "errorsmap": {str(i): [1e-13] for i in range(1, n, 2)},
    }).encode("utf8") + b"\x00\x01\x02\x03"
    rom_prefix = np.asarray([1, len(rom_hdr)], dtype="<u4").tobytes()
    (root / "roms" / "myROM.rom").write_bytes(rom_prefix + rom_hdr)
    cfg = {
        "package_type": "static_rom",
        "data_root": str(root),
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf8")
    cfg_loo = {
        "package_type": "static_rom",
        "data_root": str(root),
        "evaluation": "loo",
    }
    (root / "config_loo.json").write_text(json.dumps(cfg_loo, indent=2), encoding="utf8")
    return root


def build_response_surface(root):
    """Ansys Response Surface layout: inputs.dat + outputs.dat (2 in, 3 out).

    Includes a (0, 0) -> (0, 0, 0) zero-output row, two large linear outputs
    (mode1, mode2 ~ O(100)), and a small cubic cross-term output
    (mode3 = 0.2*x1 - 0.1*x2 + 1.5*x1^2*x2 - 1.2*x1*x2^2 ~ O(1e-3)) that would
    be hidden by row-wise vector relL2 aggregation or an incomplete cubic basis
    missing x1^2*x2 / x1*x2^2.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    pts = [
        (0.0, 0.0),
        (0.0, 0.02),
        (0.0, 0.03),
        (0.01, 0.015),
        (0.02, 0.0),
        (0.02, 0.02),
        (0.02, 0.03),
        (0.03, 0.005),
        (0.04, 0.01),
        (0.04, 0.02),
        (0.05, 0.0),
        (0.05, 0.01),
        (0.05, 0.03),
    ]
    in_lines = ["par1 ; par2"]
    out_lines = ["mode1 ; mode2 ; mode3"]
    for x1, x2 in pts:
        m1 = 1800.0 * x1 + 600.0 * x2
        m2 = 900.0 * x1 - 1400.0 * x2
        m3 = 0.02 * x1 - 0.01 * x2 + 400.0 * (x1 ** 2) * x2 - 350.0 * x1 * (x2 ** 2)
        in_lines.append(f"{x1:.6g} ; {x2:.6g}")
        out_lines.append(f"{m1:.12e} ; {m2:.12e} ; {m3:.12e}")
    (root / "inputs.dat").write_text("\n".join(in_lines) + "\n", encoding="utf8")
    (root / "outputs.dat").write_text("\n".join(out_lines) + "\n", encoding="utf8")
    cfg = {
        "package_type": "response_surface",
        "data_root": str(root),
        "evaluation": "loo",
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf8")
    return root


def build_dynamic_rom(root, n=51, seed=9):
    """Ansys Dynamic ROM layout: scenario_i/scenario_i_{exc,out}.csv."""
    root = Path(root)
    t = np.arange(n, dtype=float)
    for s in range(1, 4):
        d = root / f"scenario{s}"
        d.mkdir(parents=True, exist_ok=True)
        u1 = 300 + (700 - 300) * (t / t[-1]) * (0.5 + 0.1 * s)
        u2 = 3 + 2 * np.sin(t / (10 + s))
        y = 293 + 0.4 * (u1 - 300) + 0.5 * u2
        exc = ["flow-time;temperature;velocity"]
        exc += [f"{ti};{a};{b}" for ti, a, b in zip(t, u1, u2)]
        out = ["flow-time;avg-temperature-out"]
        out += [f"{ti};{v}" for ti, v in zip(t, y)]
        (d / f"scenario{s}_exc.csv").write_text("\n".join(exc) + "\n", encoding="utf8")
        (d / f"scenario{s}_out.csv").write_text("\n".join(out) + "\n", encoding="utf8")
    return root


def build_lti_tdvf(root, seed=18):
    """TDVF-style MIMO step-response package with two inputs and two outputs."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    inputs = ["IGBT", "Diode"]
    outputs = ["IGBT_temp", "Diode_temp"]
    refs = [295.0, 300.0]
    taus = {
        ("IGBT", "IGBT_temp"): [20.0, 100.0],
        ("IGBT", "Diode_temp"): [35.0, 140.0],
        ("Diode", "IGBT_temp"): [30.0, 120.0],
        ("Diode", "Diode_temp"): [25.0, 90.0],
    }
    gains = {
        ("IGBT", "IGBT_temp"): [8.0, 92.0],
        ("IGBT", "Diode_temp"): [0.8, 5.0],
        ("Diode", "IGBT_temp"): [0.7, 4.5],
        ("Diode", "Diode_temp"): [7.0, 93.0],
    }
    t = np.arange(0.0, 400.0, 2.0)
    for input_name in inputs:
        for output_name in outputs:
            tau = taus[(input_name, output_name)]
            gain = gains[(input_name, output_name)]
            delta = gain[0] * (1.0 - np.exp(-t / tau[0]))
            delta += gain[1] * (1.0 - np.exp(-t / tau[1]))
            values = refs[outputs.index(output_name)] + delta
            rows = [f"{ti:.8e} {yi:.8e}" for ti, yi in zip(t, values)]
            (root / f"{input_name}.{output_name}.out").write_text(
                "Convergence\n" + "\n".join(rows) + "\n", encoding="utf8")
    (root / "Input_PortNames.txt").write_text(
        " ".join(inputs) + "\n" + " ".join(outputs) + "\n", encoding="utf8")
    (root / "Input_ROMconfig.txt").write_text(
        "Fitting Method            TDVF_StepEle\n"
        "Number of Inputs          2\n"
        "Number of Outputs         2\n"
        "State Space Max Order     4\n"
        "Tolerance 0th Order       0.002\n", encoding="utf8")
    fit_rows = []
    for output_index in range(len(outputs)):
        fit_rows.append(" ".join(["2", "2"]))
    error_rows = []
    for _ in outputs:
        error_rows.append(" ".join(["0.0012", "0.0014"]))
    (root / "FitErrorInfo.txt").write_text(
        "Order matrix :\n" + "\n".join(fit_rows) +
        "\n\nFitting error matrix in time domain:\n2 2\n" +
        "\n".join(error_rows) + "\n", encoding="utf8")
    return root


def build_lpv_thermal(root, seed=19, parameters=None):
    """Small LPV package with one scheduling parameter and synthetic truth."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    inputs = ["heat_a", "heat_b"]
    outputs = ["out_temp"]
    if parameters is None:
        parameters = [1.0, 1.5, 2.0, 2.5, 3.0]
    schedule_t = np.arange(0.0, 2.0 + 0.25, 0.25)
    schedule_p = 1.5 + 0.5 * np.sin(2.0 * np.pi * schedule_t / 2.0)
    true_prediction = 293.0 + 1.6 * (1.0 - np.exp(-schedule_t / 0.7))
    for input_index, input_name in enumerate(inputs):
        for parameter in parameters:
            tau = 0.8 + 0.2 * parameter
            # Different unit gains exercise the MIMO B matrix.
            gain = 1.0 if input_index == 0 else 0.6
            t = np.arange(0.0, 4.0 + 0.25, 0.25)
            response = 293.0 + gain * (1.0 - np.exp(-t / tau))
            lines = [f"{index} {ti:.8e} {yi:.8e}"
                     for index, (ti, yi) in enumerate(zip(t, response))]
            (root / f"{input_name}_{parameter:g}LPM.txt").write_text(
                "//TimeStep flowtime out_temp\n" + "\n".join(lines) + "\n",
                encoding="utf8")
    (root / "dataInfo.txt").write_text(
        "inputNames = " + " ".join(inputs) + "\n"
        "stepValues = 1 1\n"
        "parameterNames = flow\n"
        "parameterValues = " + " ".join(f"{p:g}" for p in parameters) + "\n"
        "outputNames = " + " ".join(outputs) + "\n"
        "ROMType = lpv\n", encoding="utf8")
    schedule_values = ",".join(
        f"{ti:.8e},{pi:.8e}" for ti, pi in zip(schedule_t, schedule_p))
    truth_values = ",".join(
        f"{ti:.8e},{yi:.8e}" for ti, yi in zip(schedule_t, true_prediction))
    (root / "validation.aedt").write_text(
        "$begin 'ProjectDatasets'\n"
        "$begin '$CH33'\nID=0\n$begin 'Coordinates'\n"
        f"Points[{2 * len(schedule_t)}: {schedule_values}]\n"
        "$end 'Coordinates'\n$end '$CH33'\n"
        "$begin '$CH34'\nID=1\n$begin 'Coordinates'\n"
        f"Points[{2 * len(schedule_t)}: {truth_values}]\n"
        "$end 'Coordinates'\n$end '$CH34'\n"
        "$end 'ProjectDatasets'\n", encoding="utf8")
    return root


def build_tfrecord(root, n=2, seed=11):
    """Minimal DeepMind MeshGraphNet-style tfrecord + meta.json."""
    try:
        import tensorflow as tf
    except ImportError:
        return None
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    meta = {
        "field_names": ["mesh_pos", "cells", "node_type", "velocity", "pressure"],
        "trajectory_length": 3,
        "features": {
            "mesh_pos": {"dtype": "float32", "shape": [6, 2], "type": "static"},
            "cells": {"dtype": "int32", "shape": [4, 3], "type": "static"},
            "node_type": {"dtype": "int32", "shape": [6], "type": "static"},
            "velocity": {"dtype": "float32", "shape": [3, 6, 2], "type": "dynamic"},
            "pressure": {"dtype": "float32", "shape": [3, 6, 1], "type": "dynamic"},
        },
    }
    (root / "meta.json").write_text(json.dumps(meta), encoding="utf8")
    writer = tf.io.TFRecordWriter(str(root / "train.tfrecord"))
    cells = np.array([[0, 1, 2], [1, 3, 2], [2, 3, 4], [3, 5, 4]], dtype=np.int32)
    for _ in range(n):
        arrays = {
            "mesh_pos": rng.random((6, 2), dtype=np.float32),
            "cells": cells,
            "node_type": np.array([0, 0, 1, 0, 1, 0], dtype=np.int32),
            "velocity": rng.random((3, 6, 2), dtype=np.float32),
            "pressure": rng.random((3, 6, 1), dtype=np.float32),
        }
        ex = tf.train.Example(features=tf.train.Features(feature={
            k: tf.train.Feature(bytes_list=tf.train.BytesList(value=[v.tobytes()]))
            for k, v in arrays.items()}))
        writer.write(ex.SerializeToString())
    writer.close()
    return root


def _write_snapshot_dataset(root, mu_train, y_train, mu_val, y_val,
                            input_names, output_names, ports=None):
    """Write the shared train/validation dataset convention."""
    root = Path(root)
    train = root / "train"
    validation = root / "validation"
    train.mkdir(parents=True, exist_ok=True)
    validation.mkdir(parents=True, exist_ok=True)
    np.savetxt(train / "inputs.csv", mu_train, delimiter=",")
    np.savetxt(train / "outputs.csv", y_train, delimiter=",")
    np.savetxt(validation / "inputs.csv", mu_val, delimiter=",")
    np.savetxt(validation / "outputs.csv", y_val, delimiter=",")
    (root / "inputs.json").write_text(
        json.dumps({"names": list(input_names)}), encoding="utf8")
    (root / "outputs.json").write_text(
        json.dumps({"names": list(output_names)}), encoding="utf8")
    if ports is not None:
        (root / "ports.json").write_text(json.dumps(ports), encoding="utf8")
    return root


def build_route_a_affine(root, n_train=14, n_val=6, seed=21):
    """Known affine field with one inactive input for the Route A lstsq fit."""
    rng = np.random.default_rng(seed)
    mu_train = rng.uniform(-1.0, 1.0, size=(n_train, 3))
    mu_val = rng.uniform(-1.0, 1.0, size=(n_val, 3))

    def field(mu):
        return np.column_stack([
            1.0 + 0.5 * mu[:, 0] - 0.25 * mu[:, 1],
            -2.0 + 1.5 * mu[:, 1],
            0.75 * mu[:, 0] + 0.3 * mu[:, 1],
            4.0 - 0.1 * mu[:, 0],
            -0.5 * mu[:, 1],
        ])

    return _write_snapshot_dataset(
        root, mu_train, field(mu_train), mu_val, field(mu_val),
        ["x1", "x2", "x3"], [f"f{i}" for i in range(5)],
    )


def build_route_b_lowrank(root, n_train=30, n_val=10, n_dof=40, seed=22):
    """Rank-3 field whose parameter map is a Gaussian-kernel combination.

    The generating length scale is 1.0 in standardized parameter space, so
    the Route B RBF can represent the mapping exactly and leave-one-out
    selection should recover that scale.
    """
    rng = np.random.default_rng(seed)
    mu_train = rng.uniform(0.0, 1.0, size=(n_train, 2))
    mu_val = rng.uniform(0.05, 0.95, size=(n_val, 2))
    mean = mu_train.mean(axis=0)
    scale = np.where(mu_train.std(axis=0) > 1e-12, mu_train.std(axis=0), 1.0)
    z_train = (mu_train - mean) / scale
    z_val = (mu_val - mean) / scale

    def kernel(left, right):
        d2 = (
            np.sum(left * left, axis=1)[:, None]
            + np.sum(right * right, axis=1)[None, :]
            - 2.0 * left @ right.T
        )
        return np.exp(-np.maximum(d2, 0.0) / 2.0)

    coefficients = rng.normal(0.0, 1.0, size=(n_train, 3))
    projection = rng.normal(0.0, 1.0, size=(n_dof, 3))
    y_train = (kernel(z_train, z_train) @ coefficients) @ projection.T
    y_val = (kernel(z_val, z_train) @ coefficients) @ projection.T
    return _write_snapshot_dataset(
        root, mu_train, y_train, mu_val, y_val,
        ["x1", "x2"], [f"y{i}" for i in range(n_dof)],
        ports={"fields": ["temperature"], "field_sizes": [n_dof], "n_points": 1},
    )


def build_route_c_lti(root, n=60, seed=23):
    """Two-state LTI trajectory with full-state output for DMDc recovery."""
    rng = np.random.default_rng(seed)
    a = np.array([[0.8, 0.1], [-0.05, 0.9]])
    b = np.array([[0.2], [0.1]])
    u = rng.uniform(-1.0, 1.0, size=(n, 1))
    x = np.zeros((n, 2))
    x[0] = [1.0, -0.5]
    for step in range(1, n):
        x[step] = a @ x[step - 1] + b @ u[step - 1]
    time = np.arange(n, dtype=float) * 0.01
    n_train = int(n * 0.7)
    root = Path(root)
    train = root / "train"
    validation = root / "validation"
    train.mkdir(parents=True, exist_ok=True)
    validation.mkdir(parents=True, exist_ok=True)
    for target, sl in ((train, slice(0, n_train)), (validation, slice(n_train, n))):
        np.savetxt(target / "time.csv", time[sl], delimiter=",")
        np.savetxt(target / "inputs.csv", u[sl], delimiter=",")
        np.savetxt(target / "outputs.csv", x[sl], delimiter=",")
    (root / "inputs.json").write_text(
        json.dumps({"names": ["u1"]}), encoding="utf8")
    (root / "outputs.json").write_text(
        json.dumps({"names": ["y1", "y2"]}), encoding="utf8")
    return root


def build_route_e_quadratic(root, n_train=24, n_val=8, seed=24):
    """Known quadratic polynomial for the SMT QP response surface."""
    rng = np.random.default_rng(seed)
    x_train = rng.uniform(-1.0, 1.0, size=(n_train, 2))
    x_val = rng.uniform(-1.0, 1.0, size=(n_val, 2))

    def surface(x):
        return (
            1.0 + 2.0 * x[:, 0] - 0.5 * x[:, 1]
            + 0.3 * x[:, 0] ** 2 + 0.7 * x[:, 1] ** 2
            - 0.2 * x[:, 0] * x[:, 1]
        )[:, None]

    return _write_snapshot_dataset(
        root, x_train, surface(x_train), x_val, surface(x_val),
        ["x1", "x2"], ["y"],
    )


def _npz_bytes(arrays: dict) -> bytes:
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def build_state_space(root, n=40, seed=26, vendor_order=4):
    """Stable LTI system with complex pole pairs, one dead input and a
    ROM Builder ``.red`` container (same operators + modal truncation)."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    blocks = n // 2
    # Four slow pairs (time constants 1 .. 0.1 s) carry the response; the
    # remaining pairs are fast and weakly excited.
    sigma = np.concatenate([
        np.logspace(0.0, 1.0, 4),
        np.logspace(1.3, 2.3, blocks - 4),
    ])
    omega = rng.uniform(0.5, 3.0, size=blocks)
    a = np.zeros((n, n))
    for index in range(blocks):
        a[2 * index:2 * index + 2, 2 * index:2 * index + 2] = [
            [-sigma[index], omega[index]], [-omega[index], -sigma[index]]
        ]
    b = rng.standard_normal((n, 2))
    b[8:, :] *= 1e-4
    b[:, 1] = 0.0
    c = rng.standard_normal((2, n))
    d = np.zeros((2, 2))
    input_names = np.asarray(["force", "unused"])
    output_names = np.asarray(["y1", "y2"])
    np.savez(
        root / "system.npz", A=a, B=b, C=c, D=d,
        input_names=input_names, output_names=output_names,
        sample_time=np.asarray(0.01),
    )
    reduced = min(vendor_order, n)
    with zipfile.ZipFile(root / "system.red", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("project_config.json", json.dumps({
            "project_type": "STATESPACE", "data_file": "data.npz",
        }))
        archive.writestr("project_data.json", json.dumps({
            "id_count": 1,
            "0": {
                "name": "system", "local_file": "data.npz", "tag": "TRAINING",
                "u_label": ["force", "unused"], "y_label": ["y1", "y2"],
            },
        }))
        archive.writestr("data.npz", _npz_bytes({"A": a, "B": b, "C": c, "D": d}))
        archive.writestr("rom0.npz", _npz_bytes({
            "Ar": a[:reduced, :reduced], "Br": b[:reduced, :],
            "Cr": c[:, :reduced], "Dr": d,
        }))
        archive.writestr("project_model.json", json.dumps({
            "id_count": 1,
            "0": {
                "m_name": f"MT{reduced}", "m_type": "Modal Truncation",
                "m_order": reduced, "init_order": n, "n_stable": n,
                "res_list": [
                    {"y1": {"fidelity": 99.0}, "y2": {"fidelity": 99.0}},
                ],
                "t_fidelity": 99.0, "tf": 6.0, "zip_file": "rom0.npz",
            },
        }))
    return root


def build_all(workdir):
    workdir = Path(workdir)
    return {
        "linear": build_fixed(workdir / "linear"),
        "nonlinear": build_fixed(workdir / "nonlinear", nonlinear=True, seed=2),
        "constant": build_fixed(workdir / "constant", constant=True, seed=3),
        "underdet": build_fixed(workdir / "underdet", n_train=2, n_test=3, seed=4),
        "geometry": build_geometry(workdir / "geometry"),
        "geometry_keys": build_geometry(
            workdir / "geometry_keys", input_style="keys"),
        "scalar_linear": build_scalar(workdir / "scalar_linear"),
        "scalar_nonlinear": build_scalar(workdir / "scalar_nonlinear",
                                         nonlinear=True, seed=6),
        "scalar_constant": build_scalar(workdir / "scalar_constant",
                                        constant=True, seed=7),
        "scalar_zero": build_scalar(workdir / "scalar_zero",
                                    zero_row=True, seed=10),
        "scalar_csv": build_scalar_csv(workdir / "scalar_csv"),
        "scalar_csv_id": build_scalar_csv_id(workdir / "scalar_csv_id"),
        "parametric_series": build_parametric_series(
            workdir / "parametric_series"
        ),
        "route_c_arx": build_route_c_arx(workdir / "route_c_arx"),
        "route_a_affine": build_route_a_affine(workdir / "route_a_affine"),
        "route_b_lowrank": build_route_b_lowrank(workdir / "route_b_lowrank"),
        "route_b_field": build_route_b_field(workdir / "route_b_field"),
        "route_c_lti": build_route_c_lti(workdir / "route_c_lti"),
        "route_e_quadratic": build_route_e_quadratic(workdir / "route_e_quadratic"),
        "state_space": build_state_space(workdir / "state_space"),
        "static_rom": build_static_rom(workdir / "static_rom"),
        "response_surface": build_response_surface(workdir / "response_surface"),
        "dynamic_rom": build_dynamic_rom(workdir / "dynamic_rom"),
        "lti_tdvf": build_lti_tdvf(workdir / "lti_tdvf"),
        "lpv_thermal": build_lpv_thermal(workdir / "lpv_thermal"),
        "lpv_coarse": build_lpv_thermal(workdir / "lpv_coarse",
                                        parameters=[1.0, 2.0]),
        "tfrecord": build_tfrecord(workdir / "tfrecord"),
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for name, path in build_all(sys.argv[1]).items():
        print(f"built {name}: {path}")
