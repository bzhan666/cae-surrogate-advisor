"""Fit and validate an open-source Dynamic ROM from Twin Builder scenarios."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures

try:
    from ..loaders.official_rom_header import parse_rom_header
    from ..result_contract import write_result
except ImportError:
    _SCRIPTS = Path(__file__).resolve().parent.parent
    if str(_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS))
    from loaders.official_rom_header import parse_rom_header  # type: ignore[no-redef]
    from result_contract import write_result  # type: ignore[no-redef]


def named_ranges(names: list[str], values: np.ndarray) -> dict[str, list[float]]:
    matrix = np.asarray(values, dtype=float)
    return {
        name: [float(matrix[:, index].min()), float(matrix[:, index].max())]
        for index, name in enumerate(names)
    }


def load_scenario(root: Path, name: str) -> dict:
    directory = root / name
    exc_path = directory / f"{name}_exc.csv"
    out_path = directory / f"{name}_out.csv"
    if not exc_path.is_file() or not out_path.is_file():
        return {}
    exc = pd.read_csv(exc_path, sep=";", skipinitialspace=True)
    out = pd.read_csv(out_path, sep=";", skipinitialspace=True)
    exc.columns = [c.strip() for c in exc.columns]
    out.columns = [c.strip() for c in out.columns]
    time = exc.iloc[:, 0].to_numpy(float)
    if not np.allclose(time, out.iloc[:, 0].to_numpy(float)):
        raise ValueError(f"time grids differ: {name}")
    return {
        "time": time,
        "u": exc.iloc[:, 1:].to_numpy(float),
        "y": out.iloc[:, 1:].to_numpy(float),
        "u_names": [c.strip() for c in exc.columns[1:]],
        "y_names": [c.strip() for c in out.columns[1:]],
    }


def channel_metrics(prediction: np.ndarray, truth: np.ndarray, names: list[str]) -> dict:
    per_channel: list[dict[str, Any]] = []
    for j, name in enumerate(names):
        error = prediction[:, j] - truth[:, j]
        finite = np.isfinite(error)
        per_channel.append({
            "channel": name,
            "relL2": float(np.linalg.norm(error[finite] - 0) /
                           max(float(np.linalg.norm(truth[finite, j])), 1e-30)),
            "rmse": float(np.sqrt(np.mean(error[finite] ** 2))),
            "max_abs": float(np.max(np.abs(error[finite]))),
            "bias": float(np.mean(error[finite])),
            "nonfinite_steps": int((~finite).sum()),
        })
    finite_rels = [float(row["relL2"]) for row in per_channel]
    return {
        "per_channel": per_channel,
        "relL2_mean": float(np.mean(finite_rels)),
        "relL2_max": float(np.max(finite_rels)),
        "max_abs": float(np.max([
            float(row["max_abs"]) for row in per_channel
        ])),
        "stable": all(row["nonfinite_steps"] == 0 for row in per_channel),
    }


def static_affine(data: dict, train: list[str], validation: list[str]) -> dict:
    u_train = np.vstack([data[name]["u"] for name in train])
    y_train = np.vstack([data[name]["y"] for name in train])
    theta = np.linalg.lstsq(
        np.column_stack([np.ones(len(u_train)), u_train]), y_train, rcond=None
    )[0]
    scenarios: dict[str, Any] = {}
    for name in validation:
        scenario = data[name]
        prediction = np.column_stack(
            [np.ones(len(scenario["u"])), scenario["u"]]
        ) @ theta
        scenarios[name] = channel_metrics(prediction, scenario["y"], scenario["y_names"])
    return {"model": "instantaneous affine", "coefficients": theta.tolist(), "scenarios": scenarios}


def _features(u: np.ndarray, y: np.ndarray, degree: int) -> np.ndarray:
    raw = np.column_stack([y, u])
    poly = PolynomialFeatures(degree=degree, include_bias=False)
    return poly.fit_transform(raw)


def polynomial_narx(data: dict, train: list[str], validation: list[str],
                    degree: int = 2, memory: int = 1,
                    alpha: float = 1e-6) -> dict:
    rows, targets = [], []
    for name in train:
        scenario = data[name]
        for k in range(memory - 1, len(scenario["y"]) - 1):
            history = [
                np.r_[scenario["y"][k - lag], scenario["u"][k - lag]]
                for lag in range(memory)
            ]
            rows.append(np.concatenate(history))
            targets.append(scenario["y"][k + 1])
    raw = np.vstack(rows)
    target = np.asarray(targets)
    mean = raw.mean(axis=0)
    scale = np.where(raw.std(axis=0) == 0, 1.0, raw.std(axis=0))
    poly = PolynomialFeatures(degree=degree, include_bias=False)
    model = Ridge(alpha=alpha).fit(poly.fit_transform((raw - mean) / scale), target)
    scenarios: dict[str, Any] = {}
    for name in validation:
        scenario = data[name]
        prediction = np.zeros_like(scenario["y"])
        warmup = min(memory - 1, len(prediction))
        prediction[:warmup] = scenario["y"][:warmup]
        diverged = False
        for k in range(warmup, len(prediction) - 1):
            history_row = np.concatenate([
                np.r_[prediction[k - lag], scenario["u"][k - lag]]
                for lag in range(memory)
            ]).reshape(1, -1)
            prediction[k + 1] = model.predict(
                poly.transform((history_row - mean) / scale)
            )[0]
            if not np.isfinite(prediction[k + 1]).all() or np.max(np.abs(prediction[k + 1])) > 1e8:
                prediction[k + 1:] = np.nan
                diverged = True
                break
        metric = channel_metrics(prediction, scenario["y"], scenario["y_names"])
        metric["diverged"] = diverged
        metric["deployable"] = metric["stable"] and not diverged
        scenarios[name] = metric
    return {
        "model": f"polynomial NARX degree={degree}, memory={memory}, ridge alpha={alpha}",
        "selection": "fixed parameters; no validation split used for tuning",
        "deployable": all(
            item["stable"] and not item.get("diverged", False)
            for item in scenarios.values()
        ),
        "parameters": {
            "degree": degree,
            "memory": memory,
            "ridge_alpha": alpha,
            "feature_names": poly.get_feature_names_out().tolist(),
            "coefficients": model.coef_.tolist(),
            "intercept": model.intercept_.tolist(),
            "mean": mean.tolist(),
            "scale": scale.tolist(),
        },
        "scenarios": scenarios,
    }


def quadratic_narx(data: dict, train: list[str], validation: list[str],
                   degree: int = 2, alpha: float = 1e-6) -> dict:
    """Backward-compatible degree-2, one-step-memory NARX fit."""
    return polynomial_narx(data, train, validation, degree=degree,
                           memory=1, alpha=alpha)


def select_dynamic_model(data: dict, train: list[str], validation: list[str],
                         degree: int = 2, alpha: float = 1e-6,
                         mode: str = "auto") -> tuple[dict, dict, dict]:
    """Select a NARX structure with leave-one-learning-scenario-out only."""
    candidates: list[dict[str, Any]] = [
        {"name": "ARX1", "degree": 1, "memory": 1},
        {"name": "ARX2", "degree": 1, "memory": 2},
        {"name": "Poly2", "degree": 2, "memory": 1},
        {"name": "Poly2_M2", "degree": 2, "memory": 2},
        {"name": "Poly3_M2", "degree": 3, "memory": 2},
    ]
    if mode == "fixed":
        candidates = [{"name": f"Poly{degree}_M1", "degree": degree, "memory": 1}]
    candidate_scores: list[dict[str, Any]] = []
    fits: dict[str, Any] = {}
    for candidate in candidates:
        if len(train) > 1:
            fold_scores = []
            stable_folds = []
            for held_out in train:
                fold_train = [name for name in train if name != held_out]
                fit = polynomial_narx(
                    data, fold_train, [held_out], candidate["degree"],
                    candidate["memory"], alpha,
                )
                metric = fit["scenarios"][held_out]
                fold_scores.append(metric["relL2_max"])
                stable_folds.append(metric["stable"] and not metric.get("diverged", False))
            valid_scores = [score for score, stable in zip(fold_scores, stable_folds) if stable]
            score = float(np.mean(valid_scores)) if valid_scores else float("inf")
            stable = bool(valid_scores)
        else:
            fit = polynomial_narx(
                data, train, train, candidate["degree"], candidate["memory"], alpha,
            )
            metrics = [item for item in fit["scenarios"].values()]
            score = float(np.mean([item["relL2_max"] for item in metrics]))
            stable = all(item["stable"] and not item.get("diverged", False)
                         for item in metrics)
        candidate_scores.append({
            **candidate,
            "selection_relL2_mean": score if np.isfinite(score) else None,
            "selection_stable": stable,
        })
        fits[candidate["name"]] = candidate
    eligible = [row for row in candidate_scores if row["selection_stable"]]
    if not eligible:
        raise SystemExit("no stable Dynamic ROM candidate passed learning-only selection")
    minimum_score = min(float(row["selection_relL2_mean"]) for row in eligible)
    parsimony_band = [
        row for row in eligible
        if row["selection_relL2_mean"] <= minimum_score * 1.10
    ]
    name_order = {row["name"]: index for index, row in enumerate(candidates)}
    best = min(parsimony_band, key=lambda row: name_order[row["name"]])
    final = polynomial_narx(
        data, train, validation, best["degree"], best["memory"], alpha,
    )
    final["model"] = f"{best['name']} ({final['model']})"
    final["selection"] = (
        "leave-one-learning-scenario-out; final model refit on all learning scenarios; "
        "final validation never used for model selection"
    )
    selection = {
        "mode": mode,
        "candidates": candidate_scores,
        "selected": best["name"],
    }
    return final, selection, best


def official_header(root: Path) -> list[dict]:
    try:
        from ..loaders.official_rom_header import compact
    except ImportError:
        from loaders.official_rom_header import compact  # type: ignore[no-redef]
    return [compact(parse_rom_header(path)) for path in sorted(root.glob("roms/*.rom"))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--train", required=True)
    ap.add_argument("--validation", required=True)
    ap.add_argument("--degree", type=int, default=2)
    ap.add_argument("--memory", type=int, default=1)
    ap.add_argument("--model-selection", choices=("auto", "fixed"), default="auto")
    ap.add_argument("--alpha", type=float, default=1e-6)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    train = [x.strip() for x in args.train.split(",") if x.strip()]
    validation = [x.strip() for x in args.validation.split(",") if x.strip()]
    names = train + validation
    data = {name: load_scenario(args.root, name) for name in names}
    missing = [name for name in names if not data[name]]
    if missing:
        raise SystemExit(f"missing scenarios: {missing}")
    names = data[validation[0]]["y_names"]
    static = static_affine(data, train, validation)
    dynamic, selection, selected_candidate = select_dynamic_model(
        data, train, validation, args.degree, args.alpha, args.model_selection,
    )
    result = {
        "package_root": str(args.root),
        "train": train,
        "validation": validation,
        "input_names": data[train[0]]["u_names"],
        "output_names": names,
        "input_ranges": named_ranges(data[train[0]]["u_names"], np.vstack([
            data[name]["u"] for name in train
        ])),
        "output_ranges": named_ranges(names, np.vstack([
            data[name]["y"] for name in train
        ])),
        "static_affine": static,
        "selected_model": dynamic,
        "selected_deployable": all(v.get("deployable") for v in dynamic["scenarios"].values()),
        "model_selection": selection,
        "quadratic_narx": dynamic if selected_candidate["degree"] == 2 and selected_candidate["memory"] == 1 else None,
        "official_roms": official_header(args.root),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_result(args.out, result)
    print(json.dumps({
        "static_affine_max_relL2": max(v["relL2_max"] for v in static["scenarios"].values()),
        "selected_model": selection["selected"],
        "selected_max_relL2": max(v["relL2_max"] for v in dynamic["scenarios"].values()),
        "selected_deployable": all(v.get("deployable") for v in dynamic["scenarios"].values()),
    }, allow_nan=False))


if __name__ == "__main__":
    main()
