"""End-to-end smoke tests for the scripts and MCP companion.

    python cae_surrogate_advisor/scripts/tests/run_smoke_tests.py [--workdir DIR] [--keep] [--only a,b]

Builds synthetic datasets with make_fixtures.py and runs the per-area check
modules in this directory.  Each module exposes ``run(ctx)`` and records its
results through the shared ledger in ``smoke_lib``.

Exits 0 when every check passes, 1 otherwise. Needs numpy + pyvista; scipy
for the geometry, LTI ZOH and LPV inference cases.
A module that crashes is recorded as a failed check and the remaining modules
still run; skipped checks are listed with their reason at the end.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import test_adapters  # noqa: E402
import test_fit_jobs  # noqa: E402
import test_g0  # noqa: E402
import test_g1_geometry  # noqa: E402
import test_g1_mcp  # noqa: E402
import test_geometry  # noqa: E402
import test_mcp_contracts  # noqa: E402
import test_planning  # noqa: E402
import test_recommend  # noqa: E402
import test_route_d  # noqa: E402
import test_route_d_docker  # noqa: E402
import test_route_d_template  # noqa: E402
import test_route_f  # noqa: E402
import test_route_fits  # noqa: E402
import test_route_fits_dynamic  # noqa: E402
import test_upstream_check  # noqa: E402
from smoke_lib import SmokeContext  # noqa: E402

CHECKS = (
    ("g0", test_g0),
    ("route-fits", test_route_fits),
    ("g1-geometry", test_g1_geometry),
    ("route-fits-dynamic", test_route_fits_dynamic),
    ("route-f", test_route_f),
    ("fit-jobs", test_fit_jobs),
    ("g1-mcp", test_g1_mcp),
    ("adapters", test_adapters),
    ("planning", test_planning),
    ("recommend", test_recommend),
    ("route-d", test_route_d),
    ("route-d-docker", test_route_d_docker),
    ("route-d-template", test_route_d_template),
    ("mcp-contracts", test_mcp_contracts),
    ("geometry", test_geometry),
    ("upstream-check", test_upstream_check),
)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--workdir", default=None,
                    help="where to build the fixtures (default: temp dir)")
    ap.add_argument("--keep", action="store_true", help="keep the fixtures")
    ap.add_argument("--only", default=None,
                    help="comma-separated check names to run (default: all)")
    args = ap.parse_args()

    work = (Path(args.workdir) if args.workdir
            else Path(tempfile.mkdtemp(prefix="cae_g1_smoke_")))
    work.mkdir(parents=True, exist_ok=True)
    print(f"fixtures -> {work}", flush=True)

    selected = [name.strip() for name in (args.only or "").split(",") if name.strip()]
    unknown = [name for name in selected if name not in dict(CHECKS)]
    if unknown:
        ap.error(
            f"unknown check name(s): {', '.join(unknown)}; "
            f"known: {', '.join(name for name, _ in CHECKS)}"
        )

    ctx = SmokeContext(work)
    for name, module in CHECKS:
        if selected and name not in selected:
            continue
        print(f"\n== {name} ==", flush=True)
        try:
            module.run(ctx)
        except Exception:  # noqa: BLE001 - one crashed module must not hide the rest
            # The suite is the only gate before a release; a module that dies
            # mid-way used to take every later module's verdict with it.
            ctx.check(f"{name}: module crashed", False, traceback.format_exc()[-4000:])

    failed = [n for n, ok, _ in ctx.results if ok is False]
    skipped = [n for n, ok, _ in ctx.results if ok is None]
    passed = [n for n, ok, _ in ctx.results if ok is True]
    print(f"\n{len(passed)}/{len(ctx.results)} checks passed"
          + (f", {len(skipped)} skipped" if skipped else ""), flush=True)
    if failed:
        print("failed: " + ", ".join(failed), flush=True)
    for name in skipped:
        reason = next(detail for n, ok, detail in ctx.results if n == name and ok is None)
        print(f"skipped: {name}  [{reason}]", flush=True)
    if args.workdir is None and not args.keep:
        shutil.rmtree(work, ignore_errors=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
