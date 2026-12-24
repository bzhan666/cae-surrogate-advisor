"""Route F (projection ROM): G0 audit, fit, export, inference and planning."""
from __future__ import annotations

import importlib
import json
import time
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
        and train.get("validation_scheme", "").startswith("exact_zoh_expm_on_fom"),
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
        and projection_meta.get("truth", "").startswith("exact_zoh")
        and projection_meta.get("reference_discretization") == "exact_zoh_expm"
        and projection_meta.get("samples_per_fastest_period") is not None
        and projection_meta["samples_per_fastest_period"] >= 10
        and projection_meta.get("steps_capped") is False
        and projection_meta.get("deployable_vetoes", []) == []
        and fit.get("deployable_vetoes", []) == []
        and isinstance(train.get("implicit_euler_deviates_from_package_by"), float)
        and train["implicit_euler_deviates_from_package_by"] >= 0.0
        and isinstance(train.get("dt_times_max_abs_pole"), float),
        json.dumps({"projection": {key: projection_meta.get(key) for key in (
            "horizon", "steps", "dt", "horizon_rule")},
            "zoh": train.get("implicit_euler_deviates_from_package_by")}),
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
    # the fitter's response (the truth here is exact ZOH, the scheme the
    # package deploys), the dead input changes nothing, and the time domain
    # guard fires.  The package is also compared against an independently
    # computed exact-ZOH full-order response.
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
    # Exact-ZOH reference from the full-order fixture, computed
    # independently of the fitter so a regression in the fitter's own
    # reference rollout cannot hide behind the same code path.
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
          and integ_projection.get("shift_rule") == "dominant_stable_pole_halved"
          and integ_projection.get("krylov_basis_columns", 0) >= 8
          and integ_model.get("selected_order") == 8
          and bool(integ_attempts)
          and integ_attempts[0].get("rule") == "default_zero"
          and "singular" in str(integ_attempts[0].get("error"))
          and any(item.get("rule") == "dominant_stable_pole_halved"
                  and item.get("columns", 0) >= 8 and "error" not in item
                  for item in integ_attempts),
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

    # ---- N1: the validation truth must be the discretization the package
    # deploys.  A 5 %-damped 20-state structure used to pass at 1e-9 because
    # the FOM truth and every candidate were integrated with the same
    # over-damped backward Euler; against exact ZOH the same ROM was 1e-3.
    zeta = 0.05
    a_modal = np.zeros((20, 20))
    for index, omega in enumerate(np.linspace(0.5, 5.0, 10)):
        sigma = zeta * omega
        a_modal[2 * index:2 * index + 2, 2 * index:2 * index + 2] = [
            [-sigma, omega], [-omega, -sigma]]
    rng_modal = np.random.default_rng(5)
    b_modal = rng_modal.standard_normal((20, 1))
    c_modal = rng_modal.standard_normal((2, 20))
    modal_path = work / "modal_damped.npz"
    np.savez(modal_path, A=a_modal, B=b_modal, C=c_modal)
    modal_fit = mcp_mod.fit_surrogate(
        route="F", data_dir=str(modal_path),
        params="method=krylov;orders=16;deployable_rel_l2=1e-2",
        output=str(work / "fit_f_modal"),
    )
    modal_metrics = modal_fit.get("metrics") or {}
    modal_validation = modal_metrics.get("validation") or {}
    modal_projection = modal_metrics.get("projection") or {}
    modal_dir = Path(str(modal_fit.get("fit_dir") or ""))
    rom_prediction: np.ndarray | None = None
    fom_truth: np.ndarray | None = None
    if (modal_dir / "fit_model.npz").is_file():
        with np.load(modal_dir / "fit_model.npz", allow_pickle=False) as payload:
            rom_prediction = np.asarray(payload["step_response"], dtype=float)
            fom_truth = np.asarray(payload["fom_step_response"], dtype=float)
    reported_modal = modal_validation.get("relative_l2")
    true_error = truth_gap = None
    if (rom_prediction is not None and fom_truth is not None
            and float(modal_projection.get("dt", 0.0)) > 0.0):
        dt_modal = float(modal_projection["dt"])
        ad_modal, bd_modal = projection.discretize_zoh(a_modal, b_modal, dt_modal)
        state_m = np.zeros((20, 1))
        exact = np.empty((rom_prediction.shape[0], 1, 2))
        exact[0] = (c_modal @ state_m).T
        for step in range(rom_prediction.shape[0] - 1):
            state_m = ad_modal @ state_m + bd_modal
            exact[step + 1] = (c_modal @ state_m).T
        truth_gap = projection.relative_l2(
            fom_truth.reshape(fom_truth.shape[0], -1), exact.reshape(exact.shape[0], -1))
        true_error = projection.relative_l2(
            rom_prediction.reshape(rom_prediction.shape[0], -1),
            exact.reshape(exact.shape[0], -1))
    check(
        "route F validates against the exact ZOH truth the package deploys",
        modal_fit.get("status") in ("ok", "not_deployable")
        and modal_projection.get("reference_discretization") == "exact_zoh_expm"
        and modal_projection.get("samples_per_fastest_period", 0.0) >= 10
        and (modal_fit.get("metrics") or {}).get("deployable_vetoes") == []
        and truth_gap is not None and truth_gap < 1e-9
        and isinstance(reported_modal, float) and true_error is not None
        and reported_modal <= 3.0 * max(true_error, 1e-12)
        and true_error <= 3.0 * max(reported_modal, 1e-12)
        and (modal_fit.get("deployable") is not True or reported_modal < 1e-2),
        json.dumps({"status": modal_fit.get("status"), "reported": reported_modal,
                    "truth_gap": truth_gap, "true_error": true_error,
                    "steps": modal_projection.get("steps"),
                    "spp": modal_projection.get("samples_per_fastest_period")})[:300],
    )

    # ---- N2: the same structure under an ill-conditioned similarity
    # transform is the default-parameter case that used to raise out of the
    # scan with ``array must not contain infs or NaNs``.  An unstable
    # candidate must be skipped, never sink the fit.
    n2_failures = []
    for seed in (27, 44):
        rng_t = np.random.default_rng(seed)
        transform = np.eye(20) + 2.0 * rng_t.standard_normal((20, 20))
        try:
            inverse = np.linalg.inv(transform)
        except np.linalg.LinAlgError:
            n2_failures.append(f"seed {seed}: singular transform")
            continue
        transformed = work / f"ill_conditioned_{seed}.npz"
        np.savez(transformed, A=transform @ a_modal @ inverse, B=transform @ b_modal,
                 C=c_modal @ inverse)
        try:
            ill_fit = mcp_mod.fit_surrogate(
                route="F", data_dir=str(transformed),
                output=str(work / f"fit_f_ill_{seed}"),
            )
            ill_status = ill_fit.get("status")
            ill_validation = (ill_fit.get("metrics") or {}).get("validation") or {}
        except Exception as exc:  # noqa: BLE001
            ill_status = f"{type(exc).__name__}: {exc}"
            ill_validation = {}
        if ill_status not in ("ok", "not_deployable"):
            n2_failures.append(f"seed {seed}: {ill_status}")
        elif (ill_validation.get("relative_l2") or 0.0) > 1e6:
            n2_failures.append(
                f"seed {seed}: rel_l2 {ill_validation['relative_l2']:.3g}")
    check("route F default parameters survive an ill-conditioned 5 % structure",
          not n2_failures, "; ".join(n2_failures)[:300])

    # ---- N6: orders that cannot be built are reported, not silently
    # dropped: above the full order, or above the Krylov basis width.
    rank_path = work / "rank_deficient.npz"
    np.savez(rank_path, A=np.diag([-1.0, -1.0, -2.0, -3.0]),
             B=np.array([[1.0], [0.0], [1.0], [0.0]]), C=np.ones((1, 4)))
    dropped: dict = {}
    dropped_error = ""
    try:
        dropped_model = projection.fit(
            rank_path, projection.parse_params("orders=2,3,9;steps=20"))["model"]
        dropped = dropped_model.get("projection", {}).get("orders_dropped") or {}
    except Exception as exc:  # noqa: BLE001
        dropped_error = f"{type(exc).__name__}: {exc}"
    check("route F records orders dropped by the full order or the basis width",
          not dropped_error
          and dropped.get("9", "").startswith("order >= full order 4")
          and dropped.get("3", "").startswith("krylov: basis has 2 columns")
          and "2" not in dropped,
          dropped_error or json.dumps(dropped)[:200])

    # ---- N3: sparse D must load, a square matrix without ``_format`` must
    # be refused instead of read transposed, and a rectangular one is
    # inferred from the indptr length.
    from scipy.io import savemat  # noqa: PLC0415

    a_s = np.array([[-1.0, 0.5], [0.0, -2.0]])
    b_s = np.eye(2)
    c_s = np.eye(2)
    d_sparse = sp.csr_matrix(np.array([[0.0, 1.0], [0.0, 0.0]]))
    n3_failures = []
    payload_n3: dict = {"A": a_s, "B": b_s, "C": c_s}
    for name, value in save_npz_keys("csr", d_sparse).items():
        payload_n3[f"D_{name}"] = value
    npz_d = work / "sparse_d.npz"
    np.savez(npz_d, **payload_n3)
    try:
        fom_d = state_space.load_state_space(npz_d)
        if not np.allclose(fom_d.D, d_sparse.toarray()):
            n3_failures.append(f"npz sparse D read as {fom_d.D!r}")
    except Exception as exc:  # noqa: BLE001
        n3_failures.append(f"npz sparse D: {type(exc).__name__}: {exc}")
    mat_d = work / "sparse_d.mat"
    savemat(mat_d, {"A": a_s, "B": b_s, "C": c_s, "D": sp.csc_matrix(d_sparse)})
    try:
        fom_d = state_space.load_mat(mat_d)
        if not np.allclose(fom_d.D, d_sparse.toarray()):
            n3_failures.append(f"mat sparse D read as {fom_d.D!r}")
    except Exception as exc:  # noqa: BLE001
        n3_failures.append(f"mat sparse D: {type(exc).__name__}: {exc}")
    payload_sq: dict = {"B": b_s, "C": c_s}
    for name, value in save_npz_keys("csr", sp.csr_matrix(a_s)).items():
        if name != "format":
            payload_sq[f"A_{name}"] = value
    npz_sq = work / "square_no_format.npz"
    np.savez(npz_sq, **payload_sq)
    sq_error = ""
    try:
        state_space.load_state_space(npz_sq)
    except Exception as exc:  # noqa: BLE001
        sq_error = f"{type(exc).__name__}: {exc}"
    if "A_format" not in sq_error or "ambiguous" not in sq_error:
        n3_failures.append(f"square no-format: {sq_error or 'loaded silently'}")
    # A symmetric square matrix reads the same as CSR and CSC, so it must be
    # accepted without a format key instead of being called ambiguous.
    a_sym = np.array([[-2.0, 1.0], [1.0, -3.0]])
    payload_sym: dict = {"B": b_s, "C": c_s}
    for name, value in save_npz_keys("csr", sp.csr_matrix(a_sym)).items():
        if name != "format":
            payload_sym[f"A_{name}"] = value
    npz_sym = work / "symmetric_no_format.npz"
    np.savez(npz_sym, **payload_sym)
    try:
        fom_sym = state_space.load_state_space(npz_sym)
        if not np.allclose(fom_sym.A.toarray(), a_sym):
            n3_failures.append(f"symmetric no-format read as {fom_sym.A.toarray()!r}")
    except Exception as exc:  # noqa: BLE001
        n3_failures.append(f"symmetric no-format: {type(exc).__name__}: {exc}")
    # ``A_format = bsr`` with one-dimensional data is not a BSR matrix; the
    # loader must say so as a StateSpaceError, not leak a scipy ValueError.
    payload_bsr = dict(payload_sq)
    payload_bsr["A_format"] = np.array("bsr")
    npz_bsr = work / "bsr_bad_data.npz"
    np.savez(npz_bsr, **payload_bsr)
    bsr_error = ""
    try:
        state_space.load_state_space(npz_bsr)
    except Exception as exc:  # noqa: BLE001
        bsr_error = f"{type(exc).__name__}: {exc}"
    if not bsr_error.startswith("StateSpaceError") or "bsr" not in bsr_error or "'A'" not in bsr_error:
        n3_failures.append(f"bsr bad data: {bsr_error or 'loaded silently'}")
    b_52 = sp.csr_matrix(rng.standard_normal((5, 2)))
    payload_b: dict = {"A": np.diag([-1.0, -2.0, -3.0, -4.0, -5.0]), "C": np.ones((1, 5))}
    for name, value in save_npz_keys("csr", b_52).items():
        if name != "format":
            payload_b[f"B_{name}"] = value
    npz_b = work / "rect_no_format.npz"
    np.savez(npz_b, **payload_b)
    try:
        fom_b = state_space.load_state_space(npz_b)
        if not np.allclose(fom_b.B.toarray(), b_52.toarray()):
            n3_failures.append("rect CSR without format read transposed")
    except Exception as exc:  # noqa: BLE001
        n3_failures.append(f"rect no-format: {type(exc).__name__}: {exc}")
    check("route F loads sparse D, accepts a symmetric square matrix without a format key, "
          "refuses an asymmetric one and wraps a malformed bsr file",
          not n3_failures, "; ".join(n3_failures)[:300])

    # ---- Large sparse FOM: ARPACK in regular mode never converged on a
    # clustered spectrum and ran for a quarter of an hour before giving up,
    # so the horizon fell back to Ritz values of an unstable candidate.  The
    # dominant poles now come from shift-invert, |p| from Gershgorin, the
    # truth from second-order BDF2 substeps sized by a wall-clock budget, and
    # the ROM is compared with the exact ZOH response of the same FOM.
    n_h = 40
    a_h = sp.diags([np.ones(n_h - 1), -2 * np.ones(n_h), np.ones(n_h - 1)],
                   [-1, 0, 1], format="csr")
    b_h = np.zeros((n_h, 1))
    b_h[0, 0] = 1.0
    c_h = np.zeros((2, n_h))
    c_h[0, 0] = 1.0
    c_h[1, -1] = 1.0
    heat_path = work / "heat_sparse.npz"
    heat_payload: dict = {"B": b_h, "C": c_h}
    for name, value in save_npz_keys("csr", a_h).items():
        heat_payload[f"A_{name}"] = value
    np.savez(heat_path, **heat_payload)
    heat_error = ""
    heat_model: dict = {}
    heat_arrays: dict = {}
    try:
        heat_fit = projection.fit(heat_path, projection.parse_params(
            "orders=4,8;irka_dense_limit=4"))
        heat_model = heat_fit["model"]
        heat_arrays = heat_fit["arrays"]
    except Exception as exc:  # noqa: BLE001
        heat_error = f"{type(exc).__name__}: {exc}"
    heat_projection = heat_model.get("projection") or {}
    slowest = 4.0 * np.sin(np.pi / (2 * (n_h + 1))) ** 2
    heat_true = heat_gap = None
    if heat_arrays:
        heat_dt = float(heat_projection.get("dt", 0.0))
        heat_steps = int(heat_projection.get("steps", 0))
        fom = state_space.standardize(state_space.load_state_space(heat_path))
        exact_h = projection.zoh_step_response(fom.A, fom.B, fom.C, fom.D, heat_dt, heat_steps)
        heat_true = projection.relative_l2(heat_arrays["step_response"], exact_h)
        heat_gap = projection.relative_l2(heat_arrays["fom_step_response"], exact_h)
    # v0.25 item 8 / v0.25.1: the reference's own BDF2 error is estimated by
    # repeating the same rollout on the selected ROM against its exact ZOH.
    # On this fixture the estimate must land within a factor of a few of the
    # true FOM gap, and the capped reference must be surfaced as a warning.
    heat_estimate = heat_projection.get("reference_error_estimate")
    heat_warnings = [str(item) for item in heat_model.get("warnings") or []]
    heat_validation = heat_model.get("validation") or {}
    check("route F sizes a large sparse FOM from shift-invert poles and a budgeted BDF2 truth",
          not heat_error
          and isinstance(heat_model.get("selected_deployable"), bool)
          and heat_projection.get("poles_source") == "arpack_shift_invert_bracketed"
          and heat_projection.get("fastest_pole_source") == "gershgorin_bound_plus_dominant_poles"
          and abs(float(heat_projection.get("horizon", 0.0)) * slowest - 6.0) < 1e-6
          and heat_projection.get("reference_discretization") == "bdf2_substeps"
          and int(heat_projection.get("truth_substeps_per_sample") or 0) >= 1
          and heat_projection.get("truth_substeps_capped") is True
          and heat_projection.get("truth_substeps_rule") == "wall_clock_budget"
          and float(heat_projection.get("truth_budget_seconds") or 0.0) == 900.0
          and isinstance(heat_projection.get("truth_t_solve"), float)
          and heat_projection.get("truth_budget_exceeded") is False
          and heat_true is not None and heat_gap is not None
          and heat_gap < 1e-3
          and heat_estimate is not None and heat_gap > 0.0
          and 0.2 <= float(heat_estimate) / heat_gap <= 5.0
          and float(heat_estimate) <= 5e-6
          and any("validation reference capped" in item for item in heat_warnings)
          and abs(float(heat_validation.get("effective_relative_l2") or -1.0)
                  - (float(heat_validation.get("max_rel_l2") or 0.0) + float(heat_estimate))) < 1e-12
          and float(heat_validation.get("relative_l2") or 0.0)
          <= 3.0 * max(heat_true, 1e-12),
          heat_error or json.dumps({
              "deployable": heat_model.get("selected_deployable"),
              "horizon": heat_projection.get("horizon"),
              "reported": heat_validation.get("relative_l2"),
              "true": heat_true, "truth_gap": heat_gap, "estimate": heat_estimate,
              "warnings": heat_warnings,
              "substeps": heat_projection.get("truth_substeps_per_sample"),
              "rule": heat_projection.get("truth_substeps_rule"),
              "seconds": (heat_model.get("train_metrics") or {}).get("total_seconds")})[:400])

    # ---- v0.25.1: first-order BE cannot reach 1e-4 on a large FOM at any
    # affordable substep count, so the reference is now second-order BDF2
    # (two BE half steps to start) at the same cost per substep.  On a
    # 1600-state 2D heat model, 4 BDF2 substeps must beat 64 BE substeps by
    # more than the 4x margin the order difference predicts.
    side = 40
    n_2d = side * side
    lap_1d = sp.diags([np.ones(side - 1), -2 * np.ones(side), np.ones(side - 1)],
                      [-1, 0, 1], format="csr")
    eye_side = sp.identity(side, format="csr")
    lap_2d = (sp.kron(eye_side, lap_1d) + sp.kron(lap_1d, eye_side)).tocsr()
    b_2d = np.zeros((n_2d, 1))
    b_2d[0, 0] = 1.0
    c_2d = np.zeros((2, n_2d))
    c_2d[0, 0] = 1.0
    c_2d[1, :] = 1.0 / n_2d
    d_2d = np.zeros((2, 1))
    dt_2d, steps_2d = 0.01, 600
    exact_2d = projection.zoh_step_response(lap_2d, b_2d, c_2d, d_2d, dt_2d, steps_2d)
    be_64 = projection.relative_l2(
        projection.step_response(lap_2d, b_2d, c_2d, d_2d, dt_2d, steps_2d, 4,
                                 substeps=64, scheme="backward_euler"),
        exact_2d,
    )
    bdf2_4 = projection.relative_l2(
        projection.step_response(lap_2d, b_2d, c_2d, d_2d, dt_2d, steps_2d, 4,
                                 substeps=4, scheme="bdf2"),
        exact_2d,
    )
    bdf2_1 = projection.relative_l2(
        projection.step_response(lap_2d, b_2d, c_2d, d_2d, dt_2d, steps_2d, 4,
                                 substeps=1, scheme="bdf2"),
        exact_2d,
    )
    check("route F BDF2 reference beats backward Euler by more than its order on a 1600-state FOM",
          bdf2_4 < be_64 / 4.0 and bdf2_4 < bdf2_1 / 4.0 and bdf2_4 > 0.0,
          json.dumps({"bdf2_s1": bdf2_1, "bdf2_s4": bdf2_4, "be_s64": be_64}))

    # The same model through fit(): an explicit truth_substeps pins the
    # count (rule explicit_parameter), the ROM-based estimate must track the
    # true FOM gap, and an estimate that cannot resolve the threshold must
    # veto deployment even though the fit itself succeeded.
    heat2d_path = work / "heat2d_1600.npz"
    payload_2d: dict = {"B": b_2d, "C": c_2d, "D": d_2d}
    for name, value in save_npz_keys("csr", lap_2d).items():
        payload_2d[f"A_{name}"] = value
    np.savez(heat2d_path, **payload_2d)
    heat2d_error = ""
    heat2d_model: dict = {}
    heat2d_arrays: dict = {}
    progress_path = work / "progress_2d" / "progress.json"
    try:
        heat2d_fit = projection.fit(
            heat2d_path, projection.parse_params(
                "orders=4,8;irka_dense_limit=4;truth_substeps=4"),
            progress_path=progress_path,
        )
        heat2d_model = heat2d_fit["model"]
        heat2d_arrays = heat2d_fit["arrays"]
    except Exception as exc:  # noqa: BLE001
        heat2d_error = f"{type(exc).__name__}: {exc}"
    heat2d_projection = heat2d_model.get("projection") or {}
    heat2d_gap = heat2d_estimate = None
    if heat2d_arrays:
        fom_2d = state_space.standardize(state_space.load_state_space(heat2d_path))
        exact_fit = projection.zoh_step_response(
            fom_2d.A, fom_2d.B, fom_2d.C, fom_2d.D,
            float(heat2d_projection["dt"]), int(heat2d_projection["steps"]),
        )
        heat2d_gap = projection.relative_l2(heat2d_arrays["fom_step_response"], exact_fit)
        heat2d_estimate = heat2d_projection.get("reference_error_estimate")
    heat2d_vetoes = [str(item) for item in heat2d_model.get("deployable_vetoes") or []]
    heat2d_validation = heat2d_model.get("validation") or {}
    progress_payload = {}
    if progress_path.is_file():
        progress_payload = json.loads(progress_path.read_text(encoding="utf8"))
    check("route F explicit truth_substeps reports its rule, tracks the FOM gap and vetoes an unresolved threshold",
          not heat2d_error
          and heat2d_projection.get("reference_discretization") == "bdf2_substeps"
          and heat2d_projection.get("truth_substeps_rule") == "explicit_parameter"
          and int(heat2d_projection.get("truth_substeps_per_sample") or 0) == 4
          and heat2d_projection.get("truth_substeps_capped") is False
          and heat2d_gap is not None and heat2d_estimate is not None
          and 0.2 <= float(heat2d_estimate) / heat2d_gap <= 5.0
          and float(heat2d_estimate) > 0.5e-4
          and heat2d_model.get("selected_deployable") is False
          and any("cannot resolve" in item for item in heat2d_vetoes)
          and abs(float(heat2d_validation.get("effective_relative_l2") or -1.0)
                  - (float(heat2d_validation.get("max_rel_l2") or 0.0) + float(heat2d_estimate))) < 1e-12
          and progress_payload.get("phase") == "fit_complete"
          and progress_payload.get("selected_order") == heat2d_model.get("selected_order"),
          heat2d_error or json.dumps({
              "rule": heat2d_projection.get("truth_substeps_rule"),
              "substeps": heat2d_projection.get("truth_substeps_per_sample"),
              "gap": heat2d_gap, "estimate": heat2d_estimate,
              "vetoes": heat2d_vetoes, "deployable": heat2d_model.get("selected_deployable"),
              "effective": heat2d_validation.get("effective_relative_l2"),
              "max_rel_l2": heat2d_validation.get("max_rel_l2"),
              "progress": progress_payload.get("phase")})[:400])

    # ---- v0.25.3 P2-A / P3-E: when the reference's own BDF2 error exceeds
    # the measured error, the number is the reference's, not the ROM's.  The
    # fit says so (reference_limited plus a warning carrying the bound and
    # the cost of a finer reference), breaks the estimate down by ROM pole,
    # and records how much of the FOM spectrum the ROM carries so the
    # estimate's scope (slow-mode proxy) is visible.  At the default 1e-4
    # threshold this fit is vetoed (estimate > threshold / 2), so the
    # selection_reason carries the veto, not the order commentary.  The
    # additive effective_relative_l2 rule is unchanged.
    heat2d_warnings = [str(item) for item in heat2d_model.get("warnings") or []]
    heat2d_shares = heat2d_projection.get("estimate_pole_shares") or {}
    heat2d_top = heat2d_shares.get("top_poles") or []
    heat2d_scan = heat2d_model.get("order_scan") or []
    heat2d_reason = str(heat2d_model.get("selection_reason") or "")
    heat2d_bound_text = (
        f"bounded by {float(heat2d_validation.get('max_rel_l2') or 0.0) + float(heat2d_estimate):.3g}"
        if heat2d_estimate is not None else "bounded by ?"
    )
    check("route F flags a reference-limited fit and breaks the estimate down by pole",
          heat2d_validation.get("reference_limited") is True
          and heat2d_validation.get("reference_limited_by") == "estimate_exceeds_measured"
          and (heat2d_model.get("train_metrics") or {}).get("reference_limited") is True
          and all("reference_limited" in row for row in heat2d_scan)
          and any("dominated by the reference's own" in item for item in heat2d_warnings)
          and any(heat2d_bound_text in item and "S=8 needs about" in item
                  for item in heat2d_warnings)
          and heat2d_estimate is not None
          and heat2d_shares.get("substeps") == 4
          and 0.0 <= float(heat2d_shares.get("relative_l2_modal", -1.0)) <= 1.0
          and 1 <= len(heat2d_top) <= 3
          and all(0.0 <= float(pole["share"]) <= 1.0
                  and np.isfinite(float(pole["h_abs_lambda"]))
                  and np.isfinite(float(pole["real"])) and np.isfinite(float(pole["imag"]))
                  for pole in heat2d_top)
          and sum(float(pole["share"]) for pole in heat2d_top) <= 1.0 + 1e-12
          and isinstance(heat2d_projection.get("spectral_reach"), float)
          and 0.0 < float(heat2d_projection["spectral_reach"]) < 1.0
          and "vetoed: reference discretization error estimate" in heat2d_reason
          and heat2d_model.get("selected_deployable") is False,
          json.dumps({
              "limited": heat2d_validation.get("reference_limited"),
              "by": heat2d_validation.get("reference_limited_by"),
              "warnings": heat2d_warnings, "shares": heat2d_shares,
              "reach": heat2d_projection.get("spectral_reach"),
              "reason": heat2d_reason[-200:]})[:600])

    # The same FOM with a threshold the estimate can resolve.  Orders 20-36
    # have converged: their max_rel_l2 agree to 1e-7 while the estimate is
    # 4.5e-4, so the measured error is the reference's and the flag must hold
    # on every row (a per-row "estimate > measured" test flips on 1e-3
    # noise here).  The order commentary then names the plateau.
    plateau_model: dict = {}
    plateau_error = ""
    try:
        plateau_fit = projection.fit(
            heat2d_path, projection.parse_params(
                "orders=20,28,36;irka_dense_limit=4;truth_substeps=4;deployable_rel_l2=0.02"))
        plateau_model = plateau_fit["model"]
    except Exception as exc:  # noqa: BLE001
        plateau_error = f"{type(exc).__name__}: {exc}"
    plateau_validation = plateau_model.get("validation") or {}
    plateau_scan = plateau_model.get("order_scan") or []
    plateau_reason = str(plateau_model.get("selection_reason") or "")
    check("route F flags a converged order scan as reference-limited on every row",
          not plateau_error
          and plateau_validation.get("reference_limited") is True
          and plateau_validation.get("reference_limited_by") == "candidates_share_the_reference_error"
          and all(row.get("reference_limited") is True for row in plateau_scan)
          and len(plateau_scan) == 3
          and plateau_model.get("selected_order") == 20
          and plateau_model.get("selected_deployable") is True
          and "orders 20/28/36 indistinguishable at S=4 (reference-limited)" in plateau_reason
          and "smallest deployable order selected" in plateau_reason
          and "vetoed" not in plateau_reason,
          plateau_error or json.dumps({
              "limited": plateau_validation.get("reference_limited"),
              "by": plateau_validation.get("reference_limited_by"),
              "rows": [(row["order"], row["max_rel_l2"], row["reference_limited"]) for row in plateau_scan],
              "estimate": (plateau_model.get("projection") or {}).get("reference_error_estimate"),
              "reason": plateau_reason[-240:]})[:600])

    # Orders 8-24 under the same threshold: order 8 carries real ROM error
    # (1.85e-3 against a 4.7e-4 estimate), so the candidates are told apart
    # and the reason must not call them indistinguishable.
    spread_model: dict = {}
    spread_error = ""
    try:
        spread_fit = projection.fit(
            heat2d_path, projection.parse_params(
                "orders=8,16,24;irka_dense_limit=4;truth_substeps=4;deployable_rel_l2=0.02"))
        spread_model = spread_fit["model"]
    except Exception as exc:  # noqa: BLE001
        spread_error = f"{type(exc).__name__}: {exc}"
    spread_validation = spread_model.get("validation") or {}
    spread_reason = str(spread_model.get("selection_reason") or "")
    check("route F does not call distinguishable orders indistinguishable",
          not spread_error
          and spread_validation.get("reference_limited") is True
          and spread_validation.get("reference_limited_by") == "estimate_exceeds_measured"
          and spread_model.get("selected_order") == 8
          and spread_model.get("selected_deployable") is True
          and "reference-limited at S=4" in spread_reason
          and "indistinguishable" not in spread_reason
          and "smallest deployable order selected" in spread_reason,
          spread_error or json.dumps({
              "by": spread_validation.get("reference_limited_by"),
              "rows": [(row["order"], row["max_rel_l2"], row["reference_limited"])
                       for row in spread_model.get("order_scan") or []],
              "reason": spread_reason[-240:]})[:600])

    # An exact reference has nothing to estimate: the small diagonal system
    # reports no reference_limited, no pole breakdown and no scope warning.
    small_projection = small_model.get("projection") or {}
    check("route F reports no reference limit on an exact reference",
          (small_model.get("validation") or {}).get("reference_limited") is False
          and (small_model.get("validation") or {}).get("reference_limited_by") == "none"
          and "estimate_pole_shares" not in small_projection
          and small_projection.get("reference_error_estimate") is None
          and isinstance(small_projection.get("spectral_reach"), float)
          and 0.0 < float(small_projection["spectral_reach"]) <= 1.0
          and not any("spectral_reach" in str(item) for item in small_model.get("warnings") or []),
          json.dumps({"limited": (small_model.get("validation") or {}).get("reference_limited"),
                      "reach": small_projection.get("spectral_reach"),
                      "estimate": small_projection.get("reference_error_estimate")})[:300])

    # ---- v0.25.3 P3-E: the estimate is a BDF2 rollout of the selected ROM,
    # so it only sees the modes the ROM carries.  On a FOM whose spectrum
    # spans ten decades a slow-mode ROM has spectral_reach ~ 1e-9 and the
    # warning says the estimate bounds the slow-mode error alone.  Whether
    # the FOM's own BDF2 truth error plateaus depends on the modal weights,
    # so the truth-vs-exact and estimate numbers are recorded in the
    # detail, not asserted beyond their range.  n > 1000 keeps the
    # reference on the BDF2 path; the spectrum stops at 1e8 so the
    # shift-invert LU pivot ratio (min/max |diag U|, 2.5e-11 here) stays
    # above the 1e-12 singularity guard.
    rng_e = np.random.default_rng(3)
    n_e = 1600
    lam_e = -np.exp(rng_e.uniform(np.log(2.5e-3), np.log(1e8), n_e))
    wide_path = work / "wide_dense.npz"
    np.savez(wide_path, A=np.diag(lam_e), B=np.ones((n_e, 1)), C=np.ones((1, n_e)))
    wide_error = ""
    wide_model: dict = {}
    plateau: dict = {}
    try:
        wide_fit = projection.fit(wide_path, projection.parse_params("orders=12;steps=60;truth_substeps=4"))
        wide_model = wide_fit["model"]
        wide_proj = wide_model.get("projection") or {}
        wide_dt, wide_steps = float(wide_proj["dt"]), int(wide_proj["steps"])
        fom_e = state_space.standardize(state_space.load_state_space(wide_path))
        exact_e = projection.zoh_step_response(
            fom_e.A, fom_e.B, fom_e.C, fom_e.D, wide_dt, wide_steps)
        plateau = {
            f"truth_S{sub}": float(projection.relative_l2(projection.step_response(
                fom_e.A, fom_e.B, fom_e.C, fom_e.D,
                wide_dt, wide_steps, 3000, substeps=sub, scheme="bdf2"), exact_e))
            for sub in (4, 16)
        }
        plateau["estimate_S4"] = wide_proj.get("reference_error_estimate")
        plateau["estimate_S16"] = projection._reference_error_estimate(
            wide_fit["arrays"]["A"], wide_fit["arrays"]["B"], wide_fit["arrays"]["C"],
            np.zeros((1, 1)), wide_fit["arrays"]["step_response"], wide_dt, 3000, 16)
    except Exception as exc:  # noqa: BLE001
        wide_error = f"{type(exc).__name__}: {exc}"
    wide_proj = wide_model.get("projection") or {}
    wide_warnings = [str(item) for item in wide_model.get("warnings") or []]
    top_shares = [
        float(pole["share"])
        for pole in (wide_proj.get("estimate_pole_shares") or {}).get("top_poles") or []
    ]
    plateau_values = [plateau.get(key) for key in ("truth_S4", "truth_S16", "estimate_S16")]
    check("route F reports spectral reach and the estimate's slow-mode scope on a wide-spectrum FOM",
          not wide_error
          and wide_proj.get("reference_discretization") == "bdf2_substeps"
          and wide_proj.get("truth_substeps_per_sample") == 4
          and isinstance(wide_proj.get("reference_error_estimate"), float)
          and isinstance(wide_proj.get("spectral_reach"), float)
          and float(wide_proj["spectral_reach"]) < 1e-4
          and any("fast modes are outside the reference proxy" in item for item in wide_warnings)
          and len(top_shares) == 3
          and all(0.0 <= share <= 1.0 for share in top_shares)
          and all(isinstance(value, float) and 0.0 < value < 1.0 for value in plateau_values),
          (wide_error or json.dumps({"reach": wide_proj.get("spectral_reach"),
                                      "plateau": plateau, "warnings": wide_warnings}))[:700])

    # A truth budget that cannot afford a single substep must fail before
    # the rollout starts, with the numbers in the message.
    precheck_error = ""
    try:
        projection.fit(heat2d_path, projection.parse_params(
            "orders=4,8;irka_dense_limit=4;truth_budget_seconds=1e-9"))
    except Exception as exc:  # noqa: BLE001
        precheck_error = f"{type(exc).__name__}: {exc}"
    check("route F refuses a truth budget that cannot afford one BDF2 substep",
          precheck_error.startswith("StateSpaceError") and "truth budget" in precheck_error
          and "600 steps" in precheck_error and "timeout >=" in precheck_error
          and "S=4 needs about" in precheck_error,
          precheck_error or "fit returned without raising")

    # ---- v0.25.2 P1-A: shift-invert returns the poles nearest the shift, so
    # the single fixed shift at -1e-9 x Gershgorin landed among the fast
    # poles of a wide FEM spectrum (MotorShaft: horizon 5700x too short, no
    # signal).  The search now brackets the slowest pole; a narrow spectrum
    # still costs one eigs call and the dense path is unchanged.
    rng_w = np.random.default_rng(0)
    n_w = 4000
    lam_w = -np.exp(rng_w.uniform(np.log(2.5e-3), np.log(1e10), n_w))
    a_w = (sp.diags(lam_w, format="csc")
           + 1e-6 * sp.diags([np.ones(n_w - 1)], [1], shape=(n_w, n_w), format="csc")).tocsc()
    poles_w, source_w, search_w = projection.fom_poles(a_w, dense_limit=100)
    horizon_w, rule_w = projection.horizon_from_poles(poles_w, 6.0)
    true_w = 6.0 / float(np.min(np.abs(lam_w)))
    report_w, tau_w = projection.dominant_pole_report(poles_w)
    lam_n = -np.exp(rng_w.uniform(np.log(0.2), np.log(800.0), n_w))
    a_n = (sp.diags(lam_n, format="csc")
           + 1e-6 * sp.diags([np.ones(n_w - 1)], [1], shape=(n_w, n_w), format="csc")).tocsc()
    poles_n, source_n, search_n = projection.fom_poles(a_n, dense_limit=100)
    horizon_n, _rule_n = projection.horizon_from_poles(poles_n, 6.0)
    true_n = 6.0 / float(np.min(np.abs(lam_n)))
    poles_d, source_d, search_d = projection.fom_poles(np.diag([-0.5, -1.0, -2.0]), 10)
    check("route F brackets the slowest pole of a wide-spectrum FOM",
          source_w == "arpack_shift_invert_bracketed"
          and 1 <= len(search_w) <= 6
          and abs(horizon_w - true_w) <= 1e-6 * true_w
          and rule_w == "horizon_factor_over_slowest_stable_pole"
          and tau_w is not None
          and abs(tau_w - true_w / 6.0) <= 1e-6 * tau_w
          and len(report_w) <= 8 and report_w[0][0] < 0.0
          and all(entry["sigma"] < 0.0 and entry["min_abs_pole"] > 0.0 for entry in search_w)
          and source_n == "arpack_shift_invert_bracketed" and len(search_n) == 1
          and abs(horizon_n - true_n) <= 1e-6 * true_n
          and source_d == "dense_eigvals" and search_d == [] and poles_d.size == 3,
          json.dumps({
              "wide": {"source": source_w, "rounds": len(search_w), "horizon": horizon_w,
                       "true": true_w, "tau": tau_w, "search": search_w},
              "narrow": {"rounds": len(search_n), "horizon": horizon_n, "true": true_n},
              "dense": {"source": source_d, "log": search_d},
          })[:500])

    # ---- v0.25.2 P1-B: a zero-output channel reported |pred| / 1e-30 as its
    # relative error, so one dead channel locked max_rel_l2 at 1e23 and the
    # whole model at not_deployable without naming the channel.  Such columns
    # are now excluded from the max/mean and reported by index; when nothing
    # is resolvable the 1e-30 convention stays and says so.
    import cae_surrogate_advisor.scripts.route_fits._dataset as dataset  # noqa: PLC0415

    steps_b = 600
    truth_b = np.zeros((steps_b + 1, 3))
    truth_b[:, 0] = 1.0 - np.exp(-np.linspace(0, 6, steps_b + 1))
    truth_b[:, 1] = 0.5 * truth_b[:, 0]
    pred_b = truth_b.copy()
    pred_b[:, 0] += 1e-6
    pred_b[:, 2] += 6.69e-8 * np.sin(np.linspace(0, 1, steps_b + 1))
    metrics_b = dataset.column_metrics(pred_b, truth_b)
    zero_b = dataset.column_metrics(
        np.full((steps_b + 1, 2), 1e-6), np.zeros((steps_b + 1, 2)))
    ratio_b = dataset.column_metrics(pred_b, truth_b, unresolved_ratio=0.5)
    try:
        dataset.column_metrics(pred_b, truth_b, unresolved_ratio=-1.0)
        ratio_error = ""
    except ValueError as exc:
        ratio_error = str(exc)
    check("route F column metrics exclude unresolved columns from max_rel_l2 and name them",
          metrics_b["unresolved_columns"] == [2]
          and 1.0e-6 < float(metrics_b["max_rel_l2"]) < 1.3e-6
          and metrics_b["warnings"] == []
          and [row["column"] for row in metrics_b["per_column"]] == [0, 1, 2]
          and all(isinstance(row["relL2"], float) and np.isfinite(row["relL2"])
                  for row in metrics_b["per_column"] if row["column"] == 2)
          and abs(float(metrics_b["unresolved_rel_l2_max"])
                  - next(row["relL2"] for row in metrics_b["per_column"] if row["column"] == 2)) < 1e-18
          and abs(float(metrics_b["max_truth_norm"]) - float(np.linalg.norm(truth_b[:, 0]))) < 1e-9
          and float(metrics_b["unresolved_ratio"]) == 1e-6
          and ratio_b["unresolved_columns"] == [1, 2]
          and float(ratio_b["unresolved_ratio"]) == 0.5
          and "non-negative" in ratio_error
          and np.isfinite(float(zero_b["max_rel_l2"]))
          and zero_b["unresolved_columns"] == [0, 1]
          and zero_b["max_rel_l2"] > 1.0
          and float(zero_b["unresolved_rel_l2_max"]) > 1.0
          and any("no resolvable" in item for item in zero_b["warnings"]),
          json.dumps({"three_column": metrics_b, "ratio_0.5": ratio_b["unresolved_columns"],
                      "all_zero": zero_b, "ratio_error": ratio_error})[:400])

    # ---- v0.25.3 P3-C (4): the relevance gate is a relative-error rule, so
    # an excluded column with a large absolute error is a real defect and
    # still vetoes.  MotorShaft's excluded pairs (error 4.4e-10 against a
    # 473 largest column at a 5e-5 threshold) must not trip it.
    veto_none = projection._unresolved_veto(
        [{"error_norm": 4.4e-10}, {"error_norm": 1.0e-11}], 473.0, 5e-5)
    veto_hit = projection._unresolved_veto([{"error_norm": 0.1}], 1.0, 1e-4)
    check("route F unresolved-column backstop vetoes only on absolute error",
          veto_none is None and veto_hit is not None
          and "absolute error 0.1" in veto_hit and "0.0001 x 1" in veto_hit
          and projection._unresolved_veto([], 1.0, 1e-4) is None
          and projection._unresolved_veto([{"error_norm": 0.1}], 0.0, 1e-4) is None,
          f"{veto_none} | {veto_hit}")

    # ---- v0.25.2 P1-B (4): an output row with zero C and D is structurally
    # dead and is dropped from validation like a dead input, so it can be
    # told apart from an output the horizon merely failed to excite.  A feed-
    # through (nonzero D) keeps the output alive.
    a_o = np.diag([-1.0, -2.0, -3.0, -4.0])
    b_o = np.array([[1.0], [0.0], [1.0], [0.0]])
    c_o = np.zeros((3, 4))
    c_o[0, 0] = 1.0
    c_o[2, 2] = 1.0
    dead_path = work / "dead_output.npz"
    np.savez(dead_path, A=a_o, B=b_o, C=c_o, D=np.zeros((3, 1)))
    d_feed = np.zeros((3, 1))
    d_feed[1, 0] = 0.5
    feed_path = work / "feedthrough_output.npz"
    np.savez(feed_path, A=a_o, B=b_o, C=c_o, D=d_feed)
    dead_out_error = ""
    dead_out_model: dict = {}
    report_o: dict = {}
    fom_o = fom_f = None
    try:
        fom_o = state_space.standardize(state_space.load_state_space(dead_path))
        fom_f = state_space.standardize(state_space.load_state_space(feed_path))
        report_o = state_space.describe(fom_o)
        dead_out_model = projection.fit(
            dead_path, projection.parse_params("orders=2,3;method=krylov"))["model"]
    except Exception as exc:  # noqa: BLE001
        dead_out_error = f"{type(exc).__name__}: {exc}"
    audit_o = mcp_mod.g0_audit(str(dead_path))
    dead_channels = [row for row in dead_out_model.get("channels") or [] if row.get("dead_output")]
    dead_validation = dead_out_model.get("validation") or {}
    check("route F drops structurally dead outputs from validation and names them",
          not dead_out_error
          and fom_o is not None and fom_f is not None
          and state_space.dead_outputs(fom_o) == [1]
          and state_space.dead_outputs(fom_f) == []
          and report_o.get("dead_outputs") == [1]
          and report_o.get("live_outputs") == [0, 2]
          and dead_out_model.get("dead_outputs") == [1]
          and dead_out_model.get("live_outputs") == [0, 2]
          and len(dead_channels) == 1 and dead_channels[0].get("relL2") is None
          and np.isfinite(float(dead_validation.get("max_rel_l2", float("nan"))))
          and (dead_out_model.get("fom") or {}).get("dead_outputs") == [1]
          and audit_o.get("capabilities", {}).get("state_space_projection", {}).get("live_outputs") == [0, 2]
          and "outputs [1] are dead" in str(audit_o.get("verdict_hint")),
          dead_out_error or json.dumps({
              "report": report_o, "dead": dead_out_model.get("dead_outputs"),
              "channels": dead_channels, "audit": audit_o.get("capabilities")})[:400])

    # ---- v0.25.2 P3: progress.json is replaced atomically and keeps the
    # start time across the fitter's instances, so elapsed_s is the wall time
    # of the whole fit instead of the newest instance's.
    progress_dir = work / "progress_unit"
    progress_file = progress_dir / "progress.json"
    projection._Progress(progress_file).write("load")
    started_old = json.loads(progress_file.read_text(encoding="utf8"))["started_unix"]
    backdated = float(started_old) - 10.0
    progress_file.write_text(json.dumps({"phase": "load", "started_unix": backdated}), encoding="utf8")
    later = projection._Progress(progress_file)
    later.write("truth", samples_done=5, samples_total=10, substeps=4)
    payload_later = json.loads(progress_file.read_text(encoding="utf8"))
    original_write_text = Path.write_text

    def failing_write_text(self, *args, **kwargs):
        if self.name.endswith(".tmp"):
            raise OSError("simulated full disk")
        return original_write_text(self, *args, **kwargs)

    Path.write_text = failing_write_text  # type: ignore[method-assign]
    try:
        later.write("basis", order=4)
    finally:
        Path.write_text = original_write_text  # type: ignore[method-assign]
    payload_kept = json.loads(progress_file.read_text(encoding="utf8"))
    check("route F writes progress.json atomically and keeps the fit start time",
          payload_later["started_unix"] == backdated
          and payload_later["elapsed_s"] >= 9.5
          and payload_kept == payload_later
          and not list(progress_dir.glob("*.tmp")),
          json.dumps({"later": payload_later, "kept_phase": payload_kept.get("phase")})[:300])

    # ---- v0.25.3 P3-A: run_fitter only mkdirs the output directory, so a
    # progress.json left by an earlier run used to lend its started_unix to
    # the new fit and elapsed_s included the gap between the two runs (a
    # 0.04 s fit reported 10979 s).  The fit entry starts a fresh clock.
    stale_path = progress_dir / "stale_progress.json"
    stale_path.write_text(json.dumps({
        "phase": "export", "started_unix": time.time() - 10000.0, "elapsed_s": 10000.4,
    }), encoding="utf8")
    projection._Progress(stale_path, fresh=True).write("load")
    first_write = json.loads(stale_path.read_text(encoding="utf8"))
    stale_fit = projection.fit(
        small_path, projection.parse_params("steps=20"), progress_path=stale_path)
    second_write = json.loads(stale_path.read_text(encoding="utf8"))
    check("route F starts a new fit's progress clock instead of inheriting a stale file",
          first_write["elapsed_s"] < 1.0
          and first_write["started_unix"] > time.time() - 60.0
          and second_write["started_unix"] >= first_write["started_unix"]
          and second_write["started_unix"] > time.time() - 120.0
          and second_write["elapsed_s"] < 120.0
          and not (stale_fit["model"].get("projection") or {}).get("error"),
          json.dumps({"first": first_write, "second": second_write})[:300])

    # ---- v0.25.2 P3: a fitter killed by the timeout used to return
    # returncode 124 with an empty error; the phase and the sample counters
    # from progress.json now say where it died.
    import cae_surrogate_advisor.cae_fit_common as fit_common_mod  # noqa: PLC0415
    import cae_surrogate_advisor.cae_runtime as runtime_mod  # noqa: PLC0415

    original_run = runtime_mod.cae_runtime_run

    def killed_run(args, timeout=3600):
        target = Path(args[args.index("--output-dir") + 1])
        target.mkdir(parents=True, exist_ok=True)
        (target / "progress.json").write_text(json.dumps({
            "phase": "truth", "samples_done": 120, "samples_total": 600,
            "substeps": 4, "elapsed_s": 900.0}), encoding="utf8")
        return 124, "", "ERROR: command timed out after 900s"

    runtime_mod.cae_runtime_run = killed_run
    try:
        killed = fit_common_mod.run_fitter(
            "F", "krylov", "route_f_projection.py", data_dir, "method=krylov",
            work / "killed_fit", work / "killed_pkg", "onnx", 900)
    finally:
        runtime_mod.cae_runtime_run = original_run
    check("route F names the phase and sample counters when the fitter is killed by the timeout",
          killed.get("status") == "error" and killed.get("returncode") == 124
          and killed.get("error") == "killed in truth rollout, 120/600 samples, 4 substeps after 900s",
          json.dumps(killed)[:300])
