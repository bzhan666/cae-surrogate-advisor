"""Route F (projection ROM): G0 audit, fit, export, inference and planning."""
from __future__ import annotations

import importlib
import json
from pathlib import Path

from smoke_lib import (
    mcp_mod,
    np,
    onnx_accepted,
    surrogate_inf,
    torch_accepted,
)


def run(ctx):
    work = ctx.work
    fx = ctx.fx
    check = ctx.check
    combine = ctx.combine

    data_dir: Path = fx["state_space"]
    red_file = data_dir / "system.red"
    npz_file = data_dir / "system.npz"
    have_pymor = importlib.util.find_spec("pymor") is not None

    # ---- G0: the directory, the .npz file and the .red container all
    # route to F and report the dead input plus the vendor baseline.
    for label, target, vendors in (
        ("directory", data_dir, True),
        ("npz file", npz_file, False),
        ("red container", red_file, True),
    ):
        audit = mcp_mod.g0_audit(str(target), response_format="report")
        check(
            f"g0 state-space audit on {label} routes to F",
            audit.get("kind") == "state_space_lti"
            and audit.get("recommended_route") == "F"
            and audit.get("order") == 40
            and audit.get("dead_inputs") == [1]
            and audit.get("E_form") == "identity"
            and audit.get("capabilities", {}).get("vendor_baseline", {}).get(
                "available") is vendors
            and (not vendors or "MT4" in str(audit.get("vendor_roms")))
            and "irka" in str(audit.get("capabilities", {}).get(
                "state_space_projection", {}).get("methods"))
            and 'fit_surrogate(route="F"' in str(audit.get("next_step")),
            json.dumps({key: audit.get(key) for key in (
                "kind", "recommended_route", "order", "dead_inputs",
                "vendor_roms", "error")})[:240],
        )

    # ---- Planning: F is executable through fit_surrogate and serves both
    # deliverable intents for a state-space input.
    plan_f = mcp_mod.plan_training(str(data_dir), route="F", response_format="report")
    check(
        "plan F is executable through fit_surrogate",
        plan_f.get("route") == "F"
        and plan_f.get("executable") is True
        and plan_f["commands"].get("mcp", {}).get("tool") == "fit_surrogate"
        and plan_f["commands"]["mcp"]["arguments"].get("route") == "F"
        and plan_f.get("primary_library")
        and any("6x the slowest" in item for item in plan_f.get("acceptance_checklist", []))
        and not any("plan-only" in gap for gap in plan_f.get("gaps", [])),
        json.dumps({key: plan_f.get(key) for key in (
            "route", "executable", "commands", "gaps")})[:300],
    )
    for intent in ("scalar", "field"):
        plan_intent = mcp_mod.plan_training(
            str(data_dir), route="AUTO", task_intent=intent, response_format="report",
        )
        routing = plan_intent.get("intent_routing") or {}
        check(
            f"auto plan on state-space input with {intent} intent selects F",
            plan_intent.get("route") == "F"
            and routing.get("route_serves_intent") is True
            and plan_intent.get("executable") is True,
            json.dumps({key: plan_intent.get(key) for key in (
                "route", "executable", "intent_routing")})[:240],
        )

    if not have_pymor:
        # ---- Without pyMOR the IRKA request is refused with the install
        # command; the Krylov-only request is not blocked by pyMOR.  Direct
        # calls return the structured dict; MCP calls raise ToolError whose
        # message is the same JSON payload.
        try:
            refused = mcp_mod.fit_surrogate(
                route="F", data_dir=str(data_dir), params="method=both;orders=8",
            )
            refused_text = json.dumps(refused)
        except Exception as exc:  # noqa: BLE001
            refused_text = str(exc)
        import cae_surrogate_advisor.cae_fit_common as fit_common

        check(
            "fit_surrogate route F reports missing pyMOR for IRKA only",
            "missing required libraries" in refused_text
            and "pip install pymor" in refused_text
            and fit_common.missing_libraries("F", "krylov") == []
            and fit_common.missing_libraries("F", "both") == ["pyMOR"],
            refused_text[:200],
        )

    # ---- Fit: Krylov + IRKA scan, dead input, vendor comparison, exports.
    fit = mcp_mod.fit_surrogate(
        route="F", data_dir=str(data_dir),
        params="method=both;orders=2,4,8,16",
        export_formats="onnx,torch", output=str(work / "fit_f"),
    ) if have_pymor else mcp_mod.fit_surrogate(
        route="F", data_dir=str(data_dir),
        params="method=krylov;orders=2,4,8,16",
        export_formats="onnx,torch", output=str(work / "fit_f"),
    )
    metrics = fit.get("metrics") or {}
    validation = metrics.get("validation") or {}
    scan = metrics.get("order_scan") or []
    by_method: dict[str, dict[int, dict]] = {}
    for row in scan:
        by_method.setdefault(str(row.get("method")), {})[int(row.get("order", 0))] = row
    krylov = by_method.get("krylov", {})
    irka = by_method.get("irka", {})
    official = metrics.get("official_comparison") or {}
    train = metrics.get("train_metrics") or {}
    check(
        "fit_surrogate route F krylov+irka scan selects a deployable ROM",
        fit.get("status") == "ok"
        and fit.get("route") == "F"
        and fit.get("method") == ("both" if have_pymor else "krylov")
        and fit.get("model_type") == "continuous_lti_state_space"
        and fit.get("deployable") is True
        and metrics.get("dead_inputs") == [1]
        and {"max_rel_l2", "mean_rel_l2", "max_abs", "relative_l2"} <= set(validation)
        and validation.get("relative_l2", 1.0) < 1e-4
        and validation["relative_l2"] <= validation["max_rel_l2"] * 1.0001
        and validation["mean_rel_l2"] <= validation["max_rel_l2"]
        and sorted(krylov) == [2, 4, 8, 16]
        and krylov.get(8, {}).get("max_rel_l2", 1.0) < 1e-5
        and krylov.get(8, {}).get("stable") is True
        and (not have_pymor or (
            sorted(irka) == [2, 4, 8, 16]
            and irka.get(4, {}).get("max_rel_l2", 1.0) < 0.02
            and irka[4]["max_rel_l2"] < 0.5 * krylov[4]["max_rel_l2"]
            and irka.get(8, {}).get("max_rel_l2", 1.0) < 1e-5
            and all(row.get("stable") is True and "error" not in row
                    for row in irka.values())
            and all(row.get("irka", {}).get("projection", "").startswith("pyMOR")
                    for row in irka.values())
        ))
        and train.get("failed_candidates") == 0
        and train.get("candidates") == (8 if have_pymor else 4)
        and train.get("validation_scheme", "").startswith("implicit_euler_on_fom"),
        json.dumps({key: fit.get(key) for key in (
            "status", "deployable", "error", "error_tail")})[:200]
        + " | scan=" + json.dumps([
            (row.get("method"), row.get("order"), row.get("max_rel_l2"), row.get("error"))
            for row in scan
        ])[:420],
    )
    projection_meta = metrics.get("projection") or {}
    check(
        "route F horizon follows the slowest pole and the scan keeps the stage honest",
        abs(float(projection_meta.get("horizon", 0.0)) - 6.0) < 0.05
        and projection_meta.get("horizon_rule") == "horizon_factor_over_slowest_stable_pole"
        and projection_meta.get("steps") == 600
        and abs(float(projection_meta.get("dt", 0.0)) - 0.01) < 1e-9
        and projection_meta.get("shift_rule") == "default_zero"
        and projection_meta.get("truth", "").startswith("implicit_euler")
        and (projection_meta.get("package_step_check_zoh_vs_implicit_euler") is None
             or True)
        and isinstance(train.get("package_step_check_zoh_vs_implicit_euler"), float)
        and 0.0 <= train["package_step_check_zoh_vs_implicit_euler"] < 0.05
        and isinstance(train.get("dt_times_max_abs_pole"), float),
        json.dumps({"projection": {key: projection_meta.get(key) for key in (
            "horizon", "steps", "dt", "horizon_rule")},
            "zoh": train.get("package_step_check_zoh_vs_implicit_euler")}),
    )
    check(
        "route F official comparison simulates the .red vendor ROM",
        official.get("status") == "compared"
        and len(official.get("vendors") or []) == 1
        and official["vendors"][0].get("name") == "MT4"
        and official["vendors"][0].get("order") == 4
        and official["vendors"][0].get("simulated") is True
        and isinstance(official["vendors"][0].get("vendor_fidelity_pct"), float)
        and isinstance(official["vendors"][0].get("max_rel_l2"), float)
        and isinstance(official.get("best_max_rel_l2"), float),
        json.dumps(official)[:300],
    )

    fit_dir = Path(str(fit.get("fit_dir") or ""))
    package_dir = Path(str(fit.get("package_dir") or ""))
    model: dict = {}
    if (fit_dir / "fit_model.json").is_file():
        model = json.loads((fit_dir / "fit_model.json").read_text(encoding="utf8"))
    channels = {row["input"]: row for row in model.get("channels", [])}
    check(
        "route F fit model declares dead channels and the time-only domain guard",
        model.get("selected_order") in (8, 16)
        and model.get("method") in ("krylov", "irka")
        and model.get("dead_inputs") == [1]
        and model.get("live_inputs") == [0]
        and channels.get("unused", {}).get("dead_input") is True
        and channels.get("unused", {}).get("selected_order") == 0
        and channels.get("force", {}).get("relL2") is not None
        and model.get("domain_guard", {}).get("policy") == "time_domain_only"
        and model["domain_guard"].get("input_ranges") is None
        and model.get("deployment_formats") == ["npz", "onnx", "torch", "modelica"],
        json.dumps({key: model.get(key) for key in (
            "selected_order", "method", "dead_inputs", "live_inputs",
            "domain_guard")})[:300],
    )
    manifest: dict = {}
    if (package_dir / "metadata" / "manifest.json").is_file():
        manifest = json.loads(
            (package_dir / "metadata" / "manifest.json").read_text(encoding="utf8"))
    exports = manifest.get("exports") or {}
    check(
        "route F package exports ONNX + torch + Modelica",
        fit.get("exported") is True
        and onnx_accepted(exports.get("onnx") or {})
        and combine(torch_accepted(exports.get("torch") or {})) is not False
        and (package_dir / "model" / "LTI_ROM.mo").is_file()
        and (package_dir / "model" / "selected_model.npz").is_file()
        and (package_dir / "inference" / "predict.py").is_file()
        and str(exports.get("modelica", {}).get("status", "ok")) in ("ok", "source"),
        json.dumps({name: (entry.get("status") if isinstance(entry, dict) else entry)
                    for name, entry in exports.items()})[:240],
    )

    # ---- Package-level inference: unit step on the live input reproduces
    # the fitter's response (ZOH vs the implicit-Euler validation), the
    # dead input changes nothing, and the time domain guard fires.
    # Full validation horizon. The fitter's step_response uses implicit
    # Euler, whose fast-mode discretisation error the fitter reports; that
    # error must not be mistaken for package error, so the package is also
    # compared against the exact-ZOH full-order response.
    steps = 600
    unit = [1.0] * (steps + 1)
    request = {"inputs": {"force": unit, "unused": [0.0] * (steps + 1)}}
    prediction = surrogate_inf.predict(package_dir, request) if package_dir.is_dir() else {}
    reference = np.load(fit_dir / "fit_model.npz") if (fit_dir / "fit_model.npz").is_file() else None
    reference_response = (
        np.asarray(reference["step_response"])[:, 0, :]
        if reference is not None and "step_response" in reference.files else None
    )
    predicted = np.asarray(prediction.get("outputs", {}).get("y1") or [], dtype=float)
    zoh_error = (
        float(np.linalg.norm(predicted - reference_response[:, 0])
              / max(np.linalg.norm(reference_response[:, 0]), 1e-300))
        if reference_response is not None and predicted.size == reference_response.shape[0]
        else 1.0
    )
    # Exact-ZOH reference from the full-order fixture: the fitter's
    # step_response uses implicit Euler, whose fast-mode discretisation
    # error (reported by the fitter) must not be mistaken for package error.
    fom_error = 1.0
    if package_dir.is_dir() and npz_file.is_file() and predicted.size == steps + 1:
        from scipy.linalg import expm  # noqa: PLC0415

        with np.load(npz_file, allow_pickle=False) as fom:
            a_fom = np.asarray(fom["A"], dtype=float)
            b_fom = np.asarray(fom["B"], dtype=float)
            c_fom = np.asarray(fom["C"], dtype=float)
            d_fom = np.asarray(fom["D"], dtype=float)
            dt = float(fom["sample_time"])
        n_fom = a_fom.shape[0]
        block = np.zeros((n_fom + b_fom.shape[1],) * 2)
        block[:n_fom, :n_fom] = a_fom
        block[:n_fom, n_fom:] = b_fom
        md = expm(block * dt)
        ad, bd = md[:n_fom, :n_fom], md[:n_fom, n_fom:]
        excitation = np.zeros((steps + 1, b_fom.shape[1]))
        excitation[:, 0] = 1.0
        state = np.zeros(n_fom)
        fom_y = np.zeros((steps + 1, c_fom.shape[0]))
        for k in range(steps + 1):
            fom_y[k] = c_fom @ state + d_fom @ excitation[k]
            state = ad @ state + bd @ excitation[k]
        fom_error = float(
            np.linalg.norm(predicted - fom_y[:, 0])
            / max(np.linalg.norm(fom_y[:, 0]), 1e-300)
        )
    dead_request = {"inputs": {"force": unit, "unused": [3.0] * (steps + 1)}}
    dead_prediction = (
        surrogate_inf.predict(package_dir, dead_request) if package_dir.is_dir() else {}
    )
    applicability = prediction.get("applicability") or {}
    check(
        "route F package inference matches the exact-ZOH FOM and ignores dead inputs",
        prediction.get("finite") is True
        and prediction.get("shape") == [steps + 1, 2]
        and applicability.get("status") == "in_domain"
        and applicability.get("outside_steps") == 0
        and fom_error < 1e-5
        and zoh_error < 0.05
        and dead_prediction.get("outputs") == prediction.get("outputs"),
        json.dumps({"package_vs_exact_fom": fom_error,
                    "package_vs_implicit_euler_fit": zoh_error,
                    "applicability": applicability})[:300],
    )
    long_request = {"inputs": {"force": [1.0] * 700, "unused": [0.0] * 700}}
    long_prediction = (
        surrogate_inf.predict(package_dir, long_request) if package_dir.is_dir() else {}
    )
    refused_error = ""
    if package_dir.is_dir():
        try:
            surrogate_inf.predict(
                package_dir, {**long_request, "ood_policy": "error"},
            )
        except ValueError as exc:
            refused_error = str(exc)
    check(
        "route F time-domain guard flags and refuses extrapolation",
        (long_prediction.get("applicability") or {}).get("status") == "out_of_domain"
        and (long_prediction.get("applicability") or {}).get("outside_steps", 0) > 0
        and "horizon" in refused_error,
        json.dumps(long_prediction.get("applicability"))[:200] + " | " + refused_error,
    )

    if have_pymor:
        biorth = mcp_mod.fit_surrogate(
            route="F", data_dir=str(data_dir),
            params="method=irka;orders=8;irka_projection=biorth",
            export_formats="onnx", output=str(work / "fit_f_biorth"),
        )
        biorth_scan = (biorth.get("metrics") or {}).get("order_scan") or []
        check(
            "route F irka_projection=biorth is honoured",
            biorth.get("status") == "ok"
            and biorth.get("deployable") is True
            and len(biorth_scan) == 1
            and "biorth" in str(biorth_scan[0].get("irka", {}).get("projection"))
            and biorth_scan[0].get("max_rel_l2", 1.0) < 1e-5,
            json.dumps(biorth_scan)[:300],
        )

    # ---- A MAT v7.3 (HDF5) export is refused with an actionable message
    # instead of scipy's raw NotImplementedError.
    import cae_surrogate_advisor.scripts.route_fits._state_space as state_space  # noqa: PLC0415

    v73 = work / "v73.mat"
    v73.write_bytes(
        b"MATLAB 7.3 MAT-file".ljust(116, b" ") + b"\x00" * 8 + b"\x00\x02IM"
    )
    try:
        state_space.load_mat(v73)
        v73_error = ""
    except state_space.StateSpaceError as exc:
        v73_error = str(exc)
    except Exception as exc:  # noqa: BLE001
        v73_error = f"{type(exc).__name__}: {exc}"
    check("route F refuses MAT v7.3 with an actionable message",
          "v7.3" in v73_error and ".npz" in v73_error
          and not v73_error.startswith("NotImplementedError"),
          v73_error[:200])

    # ---- P1-1 / P1-2: every documented NPZ layout loads with and without
    # E, and standardize() accepts a dense A next to a diagonal or a dense E.
    import io  # noqa: PLC0415

    import scipy.sparse as sp  # noqa: PLC0415

    import cae_surrogate_advisor.scripts.route_fits.route_f_projection as projection  # noqa: PLC0415

    def dense(matrix):
        return matrix.toarray() if sp.issparse(matrix) else np.asarray(matrix, dtype=float)

    def save_npz_keys(fmt, matrix):
        buffer = io.BytesIO()
        sp.save_npz(buffer, sp.csr_matrix(matrix).asformat(fmt))
        buffer.seek(0)
        with np.load(buffer, allow_pickle=False) as saved:
            return {name: saved[name] for name in saved.files}

    rng = np.random.default_rng(11)
    n_e = 7
    a_e = rng.normal(size=(n_e, n_e)) - 3.0 * np.eye(n_e)
    b_e = rng.normal(size=(n_e, 2))
    c_e = rng.normal(size=(3, n_e))
    e_diag = np.diag(rng.uniform(0.5, 2.0, size=n_e))
    e_dense = e_diag.copy()
    e_dense[0, 1] = 0.3
    layout_failures = []
    layout_count = 0
    for layout in ("dense", "prefixed_csc", "prefixed_csr", "prefixed_bsr",
                   "scipy_save_npz", "structured_coo"):
        for e_label, e_matrix in (("none", None), ("diagonal", e_diag), ("dense", e_dense)):
            layout_count += 1
            payload = {}
            for key, matrix in (("A", a_e), ("B", b_e), ("C", c_e)):
                if layout == "dense":
                    payload[key] = matrix
                elif layout == "structured_coo":
                    coo = sp.coo_matrix(matrix)
                    payload[key] = np.array(
                        list(zip(coo.row, coo.col, coo.data)),
                        dtype=[("row", "<i8"), ("col", "<i8"), ("data", "<f8")],
                    )
                elif layout == "scipy_save_npz":
                    # The real scipy layout: unprefixed keys, which can only
                    # describe A; B and C stay dense.
                    if key == "A":
                        payload.update(save_npz_keys("csc", matrix))
                    else:
                        payload[key] = matrix
                else:
                    fmt = layout.split("_")[1]
                    payload.update({
                        f"{key}_{name}": value
                        for name, value in save_npz_keys(fmt, matrix).items()
                    })
            if e_matrix is not None:
                payload["E"] = e_matrix
            path = work / f"layouts_{layout}_{e_label}.npz"
            np.savez(path, **payload)
            try:
                fom = state_space.standardize(state_space.load_state_space(path))
                expected_a = a_e if e_matrix is None else np.linalg.solve(e_matrix, a_e)
                expected_b = b_e if e_matrix is None else np.linalg.solve(e_matrix, b_e)
                ok = (
                    np.allclose(dense(fom.A), expected_a)
                    and np.allclose(dense(fom.B), expected_b)
                    and fom.meta.get("standardization")
                    in ("identity", "row_scaling", "dense_solve")
                )
                detail = str(fom.meta.get("standardization"))
            except Exception as exc:  # noqa: BLE001
                ok, detail = False, f"{type(exc).__name__}: {exc}"
            if not ok:
                layout_failures.append(f"{layout}/{e_label}: {detail}")
    check("route F loads every documented NPZ layout with and without E",
          not layout_failures,
          f"{layout_count - len(layout_failures)}/{layout_count}"
          + (f"; {layout_failures[:2]}" if layout_failures else ""))

    # ---- P2-2: the Krylov fallback shift used to land exactly on a
    # full-order pole.  splu accepts that silently, the basis collapses and
    # the error blamed the requested order.  Now the pivot ratio catches it,
    # the next candidate is tried and every attempt is reported.
    a12 = np.zeros((12, 12))
    a12[0, 0] = 0.0      # integrator: the default shift 0 is singular
    a12[1, 1] = -0.1     # the old fallback shift landed exactly here
    for k in range(5):
        sigma, omega = 1.0 + k, 0.5 + 0.3 * k
        a12[2 + 2 * k:4 + 2 * k, 2 + 2 * k:4 + 2 * k] = [[-sigma, omega], [-omega, -sigma]]
    b12 = rng.standard_normal((12, 2))
    b12[:, 1] = 0.0
    integ_path = work / "integrator_pole.npz"
    np.savez(integ_path, A=a12, B=b12, C=np.eye(12))
    shift_error = ""
    integ_model = {}
    try:
        integ_model = projection.fit(integ_path, projection.parse_params("orders=8;steps=60"))["model"]
    except Exception as exc:  # noqa: BLE001
        shift_error = f"{type(exc).__name__}: {exc}"
    integ_projection = integ_model.get("projection") or {}
    integ_attempts = integ_projection.get("shift_attempts") or []
    check("route F retries a Krylov shift that lands on a full-order pole",
          not shift_error
          and integ_projection.get("shift_rule") == "dominant_stable_pole_offset_left"
          and integ_projection.get("krylov_basis_columns", 0) >= 8
          and integ_model.get("selected_order") == 8
          and bool(integ_attempts)
          and integ_attempts[0].get("rule") == "default_zero"
          and "singular" in str(integ_attempts[0].get("error")),
          shift_error or json.dumps({
              "rule": integ_projection.get("shift_rule"),
              "columns": integ_projection.get("krylov_basis_columns"),
              "attempts": [(item.get("rule"), item.get("error")) for item in integ_attempts],
          })[:300])
    singular_error = ""
    try:
        projection.krylov_basis(a12, b12[:, :1], [complex(-0.1 + 1e-14)], 8, "COLAMD")
    except Exception as exc:  # noqa: BLE001
        singular_error = f"{type(exc).__name__}: {exc}"
    check("route F krylov_basis rejects a shift sitting on a full-order pole",
          "numerically singular" in singular_error and "pivot ratio" in singular_error,
          singular_error[:200])

    # ---- P3-1: a purely imaginary pole has no decay time, but its period
    # still bounds the validation horizon (|Re p| alone gave 1 s).
    horizon, horizon_rule = projection.horizon_from_poles(np.array([0.5j, -0.5j]), 6.0)
    check("route F horizon uses the oscillation period for undamped poles",
          horizon == 12.0 and horizon_rule == "horizon_factor_over_slowest_undamped_oscillation",
          f"{horizon} {horizon_rule}")

    # ---- P3-2: the default order ladder targets large FOMs; a small system
    # gets the full order minus one instead of an error, while an explicit
    # order above the full order is still refused.
    small_path = work / "small_order.npz"
    np.savez(small_path, A=np.diag([-1.0, -2.0, -3.0, -4.0, -5.0]),
             B=np.ones((5, 1)), C=np.eye(5)[:2])
    small_error = ""
    small_model = {}
    try:
        small_model = projection.fit(small_path, projection.parse_params("steps=20"))["model"]
    except Exception as exc:  # noqa: BLE001
        small_error = f"{type(exc).__name__}: {exc}"
    check("route F defaults a small system to the full order minus one",
          not small_error
          and (small_model.get("projection") or {}).get("orders_rule") == "auto_full_order_minus_one"
          and small_model.get("selected_order") == 4,
          small_error or json.dumps(small_model.get("projection") or {})[:200])
    explicit_error = ""
    try:
        projection.fit(small_path, projection.parse_params("orders=24"))
    except Exception as exc:  # noqa: BLE001
        explicit_error = f"{type(exc).__name__}: {exc}"
    check("route F still refuses an explicit order above the full order",
          ">= the full order 5" in explicit_error and "lower orders" in explicit_error,
          explicit_error[:200])
