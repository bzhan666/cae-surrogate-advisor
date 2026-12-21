"""G0 audit for first-order state-space inputs (``.mat`` / ``.npz`` / ``.red``).

Runs as a subprocess so the MCP server never imports numpy or scipy.  The
report answers the G0 question for Route F: is this a usable LTI system, is
``E`` removable, which inputs are dead, and is there a vendor ROM to compare
against.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from .result_contract import write_result
    from .route_fits._state_space import StateSpaceError, describe, load_state_space
except ImportError:
    _SCRIPTS = Path(__file__).resolve().parent
    if str(_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS))
    from result_contract import write_result  # type: ignore[no-redef]
    from route_fits._state_space import (  # type: ignore[no-redef]
        StateSpaceError,
        describe,
        load_state_space,
    )


def audit(source: Path) -> dict:
    system = load_state_space(source)
    report = describe(system)
    report["kind"] = "state_space_lti"
    report["source"] = str(system.source)
    report["status"] = "ok"
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    try:
        report = audit(args.source.expanduser())
    except StateSpaceError as error:
        write_result(args.json_out, {
            "kind": "state_space_lti", "status": "error", "error": str(error),
        })
        print(f"state-space audit failed: {error}")
        raise SystemExit(1) from error
    write_result(args.json_out, report)
    dead = report["dead_inputs"]
    print(
        f"{report['source_kind']} state-space: order {report['order']}, "
        f"{report['n_inputs']} inputs ({len(dead)} dead), "
        f"{report['n_outputs']} outputs, E {report['E_form']}, "
        f"{len(report['vendor_roms'])} vendor ROM(s)"
    )


if __name__ == "__main__":
    main()
