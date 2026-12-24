"""Geometry-varying field build checks."""
from __future__ import annotations

import json
from pathlib import Path

from smoke_lib import (
    SCRIPTS,
    np,
)


def run(ctx):
    work = ctx.work
    cfg = ctx.cfg
    geo = ctx.geo
    run = ctx.run
    check = ctx.check
    have_scipy = ctx.shared['have_scipy']

    if not have_scipy:
        print("SKIP  geometry (scipy not installed)", flush=True)
    else:
        rc, out = run([geo, "--config", cfg["geometry"], "--svd-max", "6"])
        check("geometry", rc == 0 and "NOT linear" in out
              and "contaminated by matching error" in out)

        import cae_surrogate_advisor.scripts \
            .geometry_varying_linearity_check as geo_mod
        from scipy.spatial import cKDTree

        build_json = work / "field_build.json"
        build_dir = work / "field_dataset"
        rc, out = run([
            str(SCRIPTS / "build_field_dataset.py"),
            "--config", cfg["geometry"],
            "--output-dir", str(build_dir),
            "--json-out", str(build_json),
        ])
        built = (json.loads(build_json.read_text(encoding="utf-8-sig"))
                 if build_json.exists() else {})
        ports_path = build_dir / "ports.json"
        built_ports = (json.loads(ports_path.read_text(encoding="utf-8-sig"))
                       if ports_path.exists() else {})
        gcfg = json.loads(Path(cfg["geometry"]).read_text(encoding="utf-8-sig"))
        groot = Path(gcfg["data_root"])
        stride = int(gcfg["ref_stride"])
        ref_pts, _, _, _, _, ref_raw = geo_mod.read_case(gcfg, groot, "train", "g000")
        ref_norm = ref_pts[::stride]
        sids = sorted(path.stem for path in (groot / "train").glob("*.vtp"))
        bit_exact = True
        samples_path = build_dir / "train" / "samples.npz"
        if samples_path.exists():
            with np.load(samples_path, allow_pickle=False) as data:
                built_y = np.asarray(data["y"], dtype=float)
            for index, sid in enumerate(sids):
                pts_n, fields, _, _, _, _ = geo_mod.read_case(
                    gcfg, groot, "train", sid)
                if index == 0:
                    expected = fields[::stride].reshape(-1)
                else:
                    _, nearest = cKDTree(pts_n).query(ref_norm)
                    expected = fields[nearest].reshape(-1)
                bit_exact = bit_exact and np.array_equal(built_y[index], expected)
        else:
            bit_exact = False
        check("build_field_dataset matches G1 resampling bit for bit",
              rc == 0 and bit_exact
              and built_ports.get("fields") == ["U", "p"]
              and built_ports.get("field_sizes") == [3, 1]
              and built_ports.get("layout") == "snapshot"
              and not (build_dir / "outputs.json").exists()
              and built.get("n_points") == ref_norm.shape[0],
              f"n_points {built.get('n_points')}")
        mesh_path = build_dir / "reference_mesh.npz"
        mesh_ok = False
        if mesh_path.exists():
            with np.load(mesh_path, allow_pickle=False) as mesh:
                mesh_ok = (
                    np.array_equal(mesh["points"], ref_norm)
                    and np.array_equal(mesh["points_raw"], ref_raw[::stride])
                )
        mesh_port = built_ports.get("reference_mesh") or {}
        check("build_field_dataset writes the reference mesh next to the dataset",
              rc == 0 and mesh_ok
              and mesh_port.get("file") == "reference_mesh.npz"
              and mesh_port.get("n_points") == ref_norm.shape[0]
              and mesh_port.get("coordinates") == "bbox_normalized"
              and built.get("reference_mesh") == str(mesh_path.resolve()),
              f"{mesh_port}")
        from cae_surrogate_advisor.scripts.route_fits import route_a_lstsq as route_a
        route_a_result: dict = {}
        route_a_error = None
        try:
            route_a_result = route_a.fit(route_a.Dataset.load(build_dir), {})
        except Exception as exc:  # reported by the check, the suite continues
            route_a_error = repr(exc)
        a_mesh = (route_a_result.get("model") or {}).get("mesh") or {}
        a_arrays = route_a_result.get("arrays") or {}
        check("route A on the built dataset carries the mesh",
              route_a_error is None
              and a_mesh.get("status") == "included"
              and a_mesh.get("n_points") == ref_norm.shape[0]
              and np.array_equal(a_arrays.get("mesh_points"), ref_norm),
              f"{route_a_error} {json.dumps(a_mesh)[:160]}")
