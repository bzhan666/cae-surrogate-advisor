"""Parse Ansys Twin Builder ROM headers and emit compact structured JSON."""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path


def parse_rom_header(path: str | Path) -> dict:
    raw = Path(path).read_bytes()
    if len(raw) < 12:
        raise ValueError(f"ROM too short: {path}")
    version, json_size = struct.unpack("<II", raw[:8])
    chunk = raw[8 : 8 + json_size]
    end = chunk.rfind(b"}")
    if end < 0:
        raise ValueError(f"ROM JSON header not found: {path}")
    header = json.loads(chunk[: end + 1].decode("utf-8", errors="replace"))
    header["_path"] = str(path)
    header["_header_version"] = int(version)
    header["_json_size"] = int(json_size)
    return header


def compact(header: dict) -> dict:
    cases = []
    for case in header.get("CasesRelErr", []):
        rel = case.get("relErr")
        absolute = case.get("maxAbs")
        cases.append({
            "scenario": case.get("name"),
            "relErr": None if rel in (None, "inf") else float(rel),
            "maxAbs": None if absolute in (None, "inf") else float(absolute),
        })
    return {
        "name": header.get("name"),
        "rom_type": header.get("ROMType"),
        "is_linear": header.get("is_linear"),
        "model_complexity": header.get("modelComplexity"),
        "learn_cases": header.get("learnCases", []),
        "maxerrL2": header.get("maxerrL2"),
        "maxAbsAcc": header.get("maxAbsAcc"),
        "cases": cases,
        "path": header.get("_path"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="+")
    args = ap.parse_args()
    rows = [compact(parse_rom_header(path)) for path in args.paths]
    print(json.dumps(rows if len(rows) != 1 else rows[0], allow_nan=False))


if __name__ == "__main__":
    main()
