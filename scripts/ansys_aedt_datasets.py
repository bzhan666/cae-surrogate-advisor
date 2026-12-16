"""Extract named ProjectDatasets from an Ansys Electronics Desktop file."""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np


BEGIN = "$begin '$CH"
END = "$end 'Coordinates'"


def read_datasets(path: str | Path) -> dict[str, dict]:
    text = Path(path).read_text(errors="ignore")
    out: dict[str, dict] = {}
    pos = 0
    while True:
        start = text.find(BEGIN, pos)
        if start < 0:
            break
        end = text.find(END, start)
        if end < 0:
            break
        chunk = text[start:end]
        name = chunk.split("'", 2)[1]
        id_match = re.search(r"\bID=(\d+)", chunk)
        if not id_match:
            pos = end + len(END)
            continue
        dataset_id = int(id_match.group(1))
        point_pos = chunk.find("Points[")
        colon = chunk.find(":", point_pos)
        declared = int(chunk[point_pos + 7 : colon])
        try:
            values = np.asarray([
                float(value)
                for value in chunk[colon + 1 :].replace("\n", " ").replace("]", "").split(",")
                if value.strip()
            ])
        except ValueError:
            values = np.asarray([])
        times = values[0::2]
        series = values[1::2]
        finite = np.isfinite(values).all()
        out[name] = {
            "id": dataset_id,
            "declared_points": declared,
            "pairs": int(len(values) // 2),
            "time_min": float(times.min()) if len(times) else None,
            "time_max": float(times.max()) if len(times) else None,
            "value_min": float(series.min()) if len(series) else None,
            "value_max": float(series.max()) if len(series) else None,
            "finite": bool(finite),
            "time": times.tolist(),
            "value": series.tolist(),
        }
        pos = end + len(END)
    return out


def compact(datasets: dict[str, dict]) -> list[dict]:
    return [{key: value for key, value in row.items() if key not in ("time", "value")}
            for row in datasets.values()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("aedt_file")
    ap.add_argument("--full", action="store_true", help="include time/value arrays")
    args = ap.parse_args()
    datasets = read_datasets(args.aedt_file)
    payload = datasets if args.full else compact(datasets)
    print(json.dumps(payload, allow_nan=False))


if __name__ == "__main__":
    main()
