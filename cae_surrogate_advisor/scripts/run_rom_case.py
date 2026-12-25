"""Detect and run an open-source ROM baseline from one case root."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    from .result_contract import read_result, write_result
except ImportError:
    from result_contract import read_result, write_result  # type: ignore[no-redef]

SCRIPTS = Path(__file__).resolve().parent


def compact_script_result(script: str, result: dict) -> dict | None:
    name = Path(script).name
    if name == "fit_dynamic_rom.py":
        selection = result.get("model_selection") or {}
        selected = result.get("selected_model") or {}
        metrics = selected.get("scenarios") or {}
        static_metrics = (result.get("static_affine") or {}).get("scenarios") or {}
        return {
            "static_affine_max_relL2": max(
                (item["relL2_max"] for item in static_metrics.values()),
                default=None,
            ),
            "selected_model": selection.get("selected"),
            "selected_max_relL2": max(
                (item["relL2_max"] for item in metrics.values()), default=None
            ),
            "selected_deployable": bool(metrics) and all(
                item.get("deployable") for item in metrics.values()
            ),
        }
    if name == "fit_lti_state_space.py":
        compact = {
            key: result.get(key) for key in (
                "retained_channels", "retained_relL2_max", "retained_relL2_mean",
                "selected_deployable", "deployable_basis", "deployable_threshold",
            )
        }
        if "official_comparison_status" in result:
            compact["official_comparison_status"] = result["official_comparison_status"]
        return compact
    if name == "fit_lpv.py":
        primary = result.get("state_space_lpv") or result.get("causal_lpv") or {}
        compact = {
            "inputs": primary.get("inputs"),
            "outputs": primary.get("outputs"),
            "parameters": primary.get("parameters"),
            "steps": len(primary.get("validation_time") or []),
            "selected_deployable": result.get("selected_deployable"),
            "deployable_basis": result.get("deployable_basis"),
            "deployable_threshold": result.get("deployable_threshold"),
        }
        if result.get("reference_comparison"):
            compact["reference_comparison"] = result["reference_comparison"]
        loo = [
            item.get("max_relL2_delta")
            for model in (result.get("state_space_lpv"), result.get("causal_lpv"))
            if model
            for item in ((model.get("uncertainty") or {}).get("per_output") or {}).values()
            if item.get("max_relL2_delta") is not None
        ]
        compact["leave_one_out_relL2_max"] = max(loo) if loo else None
        return compact
    return result


def discover_dynamic(root: Path) -> Path | None:
    candidates = []
    for path in [root, *root.glob("*"), *root.glob("*/*")]:
        if not path.is_dir():
            continue
        scenario_dirs = [
            child for child in path.iterdir()
            if child.is_dir()
            and (child / f"{child.name}_exc.csv").is_file()
            and (child / f"{child.name}_out.csv").is_file()
        ]
        if scenario_dirs:
            candidates.append(path)
    return min(candidates, key=lambda path: len(path.parts)) if candidates else None


def discover_lti(root: Path) -> Path | None:
    candidates = [
        path for path in [root, *root.glob("*"), *root.glob("*/*"), *root.glob("*/*/*")]
        if path.is_dir() and (path / "Input_PortNames.txt").is_file()
        and list(path.glob("*.out"))
    ]
    if not candidates:
        return None
    depth = min(len(path.parts) for path in candidates)
    same_depth = sorted(
        path for path in candidates if len(path.parts) == depth
    )
    # A variant that ships FitErrorInfo.txt is the one Twin Builder fitted;
    # its time-domain error matrix is the vendor baseline for the comparison.
    fitted = [path for path in same_depth if (path / "FitErrorInfo.txt").is_file()]
    return (fitted or same_depth)[0]


def discover_lpv(root: Path) -> Path | None:
    candidates = [
        path for path in [root, *root.glob("*"), *root.glob("*/*")]
        if path.is_dir() and (path / "dataInfo.txt").is_file()
    ]
    return min(candidates, key=lambda path: len(path.parts)) if candidates else None


def scenarios(root: Path) -> list[str]:
    return sorted(path.name for path in root.iterdir()
                  if path.is_dir() and (path / f"{path.name}_exc.csv").is_file()
                  and (path / f"{path.name}_out.csv").is_file())


def infer_dynamic_split(root: Path, all_scenarios: list[str]) -> tuple[list[str], list[str]]:
    from loaders.official_rom_header import parse_rom_header
    learned = set()
    for path in sorted(root.glob("roms/*.rom")):
        try:
            learned.update(parse_rom_header(path).get("learnCases", []))
        except Exception:
            continue
    if learned and set(learned).issubset(all_scenarios):
        train = sorted(learned)
        validation = sorted(set(all_scenarios) - learned)
        return train, validation
    raise SystemExit("cannot infer Dynamic ROM split; pass --train and --validation")


def run_script(
    script: str, args: list[str], timeout: int | None,
    result_path: Path | None = None,
) -> dict:
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS / script), *args],
        capture_output=True, text=True, timeout=timeout or None,
        encoding="utf8", errors="replace",
    )
    text = proc.stdout + proc.stderr
    compact = None
    if result_path is not None:
        try:
            compact = compact_script_result(script, read_result(result_path))
        except Exception:
            compact = None
    return {"returncode": proc.returncode, "compact": compact, "report_tail": text[-3000:]}


def compare_dynamic(result: dict, validation: list[str]) -> list[dict]:
    rows = []
    vendor_rows = {
        case.get("scenario"): case
        for header in result.get("official_roms", [])
        for case in header.get("cases", [])
    }
    selected = result.get("selected_model") or result.get("quadratic_narx") or {}
    narx = selected.get("scenarios", {})
    for name in validation:
        vendor = vendor_rows.get(name, {})
        model_metrics = narx.get(name, {})
        missing = []
        if not vendor:
            missing.append("vendor")
        if not model_metrics:
            missing.append("open_source")
        if missing:
            rows.append({
                "scenario": name,
                "status": (
                    "missing_" + "_and_".join(missing)
                    if len(missing) > 1 else f"missing_{missing[0]}"
                ),
                "missing": missing,
                "vendor_relErr": vendor.get("relErr"),
                "vendor_maxAbs": vendor.get("maxAbs"),
                "open_source_relL2": model_metrics.get("relL2_max"),
                "open_source_max_abs": model_metrics.get("max_abs"),
                "stable": model_metrics.get("stable"),
                "diverged": model_metrics.get("diverged"),
            })
            continue
        rows.append({
            "scenario": name,
            "status": "compared",
            "vendor_relErr": vendor.get("relErr"),
            "vendor_maxAbs": vendor.get("maxAbs"),
            "open_source_relL2": model_metrics.get("relL2_max"),
            "open_source_relL2_percent": 100.0 * model_metrics.get("relL2_max", 0.0),
            "open_source_max_abs": model_metrics.get("max_abs"),
            "stable": model_metrics.get("stable"),
            "diverged": model_metrics.get("diverged"),
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--package-type", choices=("auto", "dynamic", "lti", "lpv"), default="auto")
    ap.add_argument("--train")
    ap.add_argument("--validation")
    ap.add_argument("--aedt-file", type=Path)
    ap.add_argument("--schedule-dataset")
    ap.add_argument("--amplitudes", default="1,1,1")
    ap.add_argument("--degree", type=int, default=2)
    ap.add_argument("--memory", type=int, default=1)
    ap.add_argument("--model-selection", choices=("auto", "fixed"), default="auto")
    ap.add_argument("--alpha", type=float, default=1e-6)
    ap.add_argument("--lpv-method", choices=("state_space", "causal", "both"), default="both")
    ap.add_argument("--reference-map")
    ap.add_argument("--zero-tolerance", type=float, default=0.002)
    ap.add_argument("--deployable-rel-l2", type=float, default=0.05,
                    help="LTI/LPV relL2 ceiling for selected_deployable")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--export-dir", type=Path)
    ap.add_argument("--export-formats", default="onnx",
                    help="Comma-separated derived formats written into the package")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if not math.isfinite(args.deployable_rel_l2) or args.deployable_rel_l2 <= 0:
        raise SystemExit("deployable-rel-l2 must be a finite positive number")

    package_type = args.package_type
    if package_type == "auto":
        if discover_dynamic(args.root):
            package_type = "dynamic"
        elif discover_lti(args.root):
            package_type = "lti"
        elif discover_lpv(args.root):
            package_type = "lpv"
        else:
            raise SystemExit(f"no supported ROM layout under {args.root}")

    if package_type == "dynamic":
        package_root = discover_dynamic(args.root) or args.root
        all_scenarios = scenarios(package_root)
        train = [x.strip() for x in args.train.split(",")] if args.train else None
        validation = [x.strip() for x in args.validation.split(",")] if args.validation else None
        if train is None or validation is None:
            train, validation = infer_dynamic_split(package_root, all_scenarios)
        script_args = [
            "--root", str(package_root), "--train", ",".join(train),
            "--validation", ",".join(validation), "--degree", str(args.degree),
            "--memory", str(args.memory), "--alpha", str(args.alpha),
            "--model-selection", args.model_selection,
        ]
        script = "route_fits/fit_dynamic_rom.py"
    elif package_type == "lti":
        package_root = discover_lti(args.root) or args.root
        script_args = [
            "--package", str(package_root), "--zero-tolerance", str(args.zero_tolerance),
            "--deployable-rel-l2", repr(args.deployable_rel_l2),
        ]
        script = "route_fits/fit_lti_state_space.py"
    else:
        package_root = discover_lpv(args.root) or args.root
        if not args.aedt_file or not args.schedule_dataset:
            raise SystemExit("LPV requires --aedt-file and --schedule-dataset")
        script_args = [
            "--data-root", str(package_root), "--aedt-file", str(args.aedt_file),
            "--schedule-dataset", args.schedule_dataset, "--amplitudes", args.amplitudes,
            "--method", args.lpv_method,
            "--deployable-rel-l2", repr(args.deployable_rel_l2),
        ]
        if args.reference_map:
            script_args.extend(["--reference-map", args.reference_map])
        script = "route_fits/fit_lpv.py"

    output_path = args.out.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    script_args.extend(["--out", str(output_path)])
    execution = run_script(script, script_args, args.timeout, output_path)
    result = json.loads(output_path.read_text(encoding="utf-8-sig")) if output_path.exists() else {}
    comparison = compare_dynamic(result, validation) if package_type == "dynamic" and validation else []
    export = None
    if args.export_dir:
        export_args = ["--result", str(output_path), "--output-dir", str(args.export_dir),
                       "--kind", package_type, "--package-root", str(package_root)]
        export_args.extend(["--export-formats", args.export_formats])
        with tempfile.TemporaryDirectory(prefix="cae_export_result_") as temp_dir:
            export_json = Path(temp_dir) / "export_result.json"
            export_args.extend(["--json-out", str(export_json)])
            export_execution = run_script(
                "export_surrogate_package.py", export_args, args.timeout, export_json
            )
        export = {
            "returncode": export_execution["returncode"],
            "compact": export_execution["compact"],
            "path": (
                export_execution["compact"].get("output_dir")
                if export_execution.get("compact") else str(args.export_dir)
            ),
        }
    if package_type == "lti":
        official_status = str(result.get("official_comparison_status") or "missing")
    else:
        official_status = (
            "compared" if any(row.get("status") == "compared" for row in comparison)
            else "missing" if package_type == "dynamic" and validation else
            "no_vendor_baseline"
        )
    payload = {
        "root": str(args.root),
        "package_type": package_type,
        "package_root": str(package_root),
        "train": train if package_type == "dynamic" else None,
        "validation": validation if package_type == "dynamic" else None,
        "execution": execution,
        "official_comparison": comparison,
        "official_comparison_status": official_status,
        "export": export,
        "result_path": str(output_path),
    }
    write_result(args.out.with_suffix(".run.json"), payload)
    portable_model = None
    if export and export.get("returncode") == 0:
        candidate = Path(export["path"]) / "model" / "selected_model.npz"
        portable_model = str(candidate) if candidate.is_file() else None
    print(json.dumps({
        "package_type": package_type,
        "returncode": execution["returncode"],
        "compact": execution.get("compact"),
        "official_comparison_count": sum(
            1 for row in comparison if row.get("status") == "compared"
        ),
        "official_comparison_missing": sum(
            1 for row in comparison if row.get("status", "compared") != "compared"
        ),
        "exported": bool(export and export.get("returncode") == 0),
        "portable_model": portable_model,
    }, allow_nan=False))


if __name__ == "__main__":
    main()
