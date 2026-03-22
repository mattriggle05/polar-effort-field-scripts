"""
exporter.py — Write completed effort fields to disk in a format that is
trivially readable from C++/CUDA without any third-party library.

Output per finger
-----------------
<output_dir>/<finger>.bin
    Raw row-major float32 binary blob.
    Dimensions and coordinate metadata are in the sidecar JSON.
    Load in C++ with: fread(buf, sizeof(float), width * height, fp)
    Load in CUDA with: cudaMemcpy after reading into a host buffer.

<output_dir>/<finger>.json
    Metadata sidecar.  Fields:
        finger      : str   — finger name
        hand        : str   — "right" (always, for now)
        width       : int   — number of columns (x direction)
        height      : int   — number of rows    (y direction)
        origin_x    : float — x mm of grid[0, 0]
        origin_y    : float — y mm of grid[0, 0]
        resolution  : float — mm per cell
        dtype       : str   — "float32"
        layout      : str   — "row_major" (row = y, col = x)
        effort_min  : float — actual min value in this grid
        effort_max  : float — actual max value in this grid

<output_dir>/session.json
    Top-level index listing every finger file written in this session.

Public API
----------
export_field(field, output_dir, hand="right") -> tuple[Path, Path]
export_session_index(fields, output_dir) -> Path
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from polar_field_creator.interpolator import EffortField


def export_field(
    field:      EffortField,
    output_dir: str | Path,
    hand:       str = "right",
) -> tuple[Path, Path]:
    """
    Write one finger's effort field to <output_dir>/<finger>.bin and .json.

    Returns (bin_path, json_path).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    bin_path  = output_dir / f"{field.finger}.bin"
    json_path = output_dir / f"{field.finger}.json"

    # --- Binary ---
    # Ensure row-major (C order) float32 before writing
    data = np.ascontiguousarray(field.grid, dtype=np.float32)
    with bin_path.open("wb") as fh:
        fh.write(data.tobytes())

    # --- JSON sidecar ---
    meta = {
        "finger":     field.finger,
        "hand":       hand,
        "width":      field.width,
        "height":     field.height,
        "origin_x":   round(field.origin_x,   4),
        "origin_y":   round(field.origin_y,   4),
        "resolution": round(field.resolution, 4),
        "dtype":      "float32",
        "layout":     "row_major",
        "effort_min": round(float(field.grid.min()), 6),
        "effort_max": round(float(field.grid.max()), 6),
    }
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    print(
        f"  [{field.finger}] Exported  "
        f"{field.width}×{field.height} grid "
        f"→ {bin_path.name}  ({data.nbytes / 1024:.1f} KB)"
    )
    return bin_path, json_path


def export_session_index(
    fields:     Sequence[EffortField],
    output_dir: str | Path,
    hand:       str = "right",
) -> Path:
    """
    Write a top-level session.json that lists all fingers in this session.
    Useful for the C++ side to discover available files without hard-coding.
    """
    output_dir = Path(output_dir)
    index_path = output_dir / "session.json"

    index = {
        "hand":    hand,
        "fingers": [f.finger for f in fields],
        "files": {
            f.finger: {
                "bin":  f"{f.finger}.bin",
                "meta": f"{f.finger}.json",
            }
            for f in fields
        },
    }

    with index_path.open("w", encoding="utf-8") as fh:
        json.dump(index, fh, indent=2)

    print(f"  Session index → {index_path}")
    return index_path
