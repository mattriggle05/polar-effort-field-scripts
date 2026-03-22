"""
loader.py — Load and validate the raw JSON produced by the resting-position
measurer app.

Public API
----------
load_session(path) -> dict[str, FingerData]
    Parse a JSON file and return one FingerData per finger name.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

# Valid finger names (right hand).  Order matches anatomical index.
VALID_FINGERS = {"thumb", "index", "middle", "ring", "pinky"}
VALID_DIFFICULTIES = {"easy", "medium", "hard"}


@dataclass
class FingerData:
    """All data for a single finger from one measurement session."""

    finger: str
    """Canonical finger name, e.g. 'pinky'."""

    rest_x: float
    rest_y: float
    """Resting position in screen-space mm."""

    # Keyed by difficulty level ("easy" / "medium" / "hard").
    # Each value is an (N, 2) float64 array of [x, y] sample points.
    samples: dict[str, np.ndarray] = field(default_factory=dict)

    # Populated by the outlier detection step — indices into the
    # concatenated sample array that are flagged as outliers.
    outlier_mask: Optional[np.ndarray] = None

    def all_points(self) -> np.ndarray:
        """Return all sample points stacked as (N, 2), regardless of difficulty."""
        arrays = [pts for pts in self.samples.values() if len(pts) > 0]
        if not arrays:
            return np.empty((0, 2), dtype=np.float64)
        return np.vstack(arrays)

    def all_points_with_effort(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Return (points, efforts) where points is (N, 2) and efforts is (N,),
        using the EFFORT_MAP values from config.
        """
        from polar_field_creator.config import EFFORT_MAP

        point_lists: list[np.ndarray] = []
        effort_lists: list[np.ndarray] = []

        for difficulty, pts in self.samples.items():
            if len(pts) == 0:
                continue
            effort_val = EFFORT_MAP[difficulty]
            point_lists.append(pts)
            effort_lists.append(np.full(len(pts), effort_val, dtype=np.float64))

        if not point_lists:
            return np.empty((0, 2)), np.empty((0,))

        return np.vstack(point_lists), np.concatenate(effort_lists)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def load_session(path: str | Path) -> dict[str, FingerData]:
    """
    Parse the JSON file at *path* and return a dict mapping finger name →
    FingerData.

    Raises
    ------
    ValueError
        If the JSON is structurally invalid (missing keys, wrong types, etc.)
    """
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        raw = json.load(fh)

    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a top-level JSON object, got {type(raw)}")

    result: dict[str, FingerData] = {}

    for key, obj in raw.items():
        finger_name = _require_str(obj, "finger", context=key)
        if finger_name not in VALID_FINGERS:
            raise ValueError(
                f"{key}: unrecognised finger name '{finger_name}'. "
                f"Expected one of {VALID_FINGERS}."
            )

        rest_x = _require_float(obj, "x", context=key)
        rest_y = _require_float(obj, "y", context=key)

        reach = obj.get("reach")
        if not isinstance(reach, dict):
            raise ValueError(f"{key}: 'reach' must be a JSON object")

        samples: dict[str, np.ndarray] = {}
        for difficulty in VALID_DIFFICULTIES:
            raw_pts = reach.get(difficulty, [])
            samples[difficulty] = _parse_point_list(raw_pts, context=f"{key}.reach.{difficulty}")

        result[finger_name] = FingerData(
            finger=finger_name,
            rest_x=rest_x,
            rest_y=rest_y,
            samples=samples,
        )

    if not result:
        raise ValueError(f"{path}: no finger data found")

    return result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_point_list(raw: object, context: str) -> np.ndarray:
    """Convert a list of {x, y} dicts to an (N, 2) float64 array."""
    if not isinstance(raw, list):
        raise ValueError(f"{context}: expected a list of points, got {type(raw)}")

    rows: list[list[float]] = []
    for i, pt in enumerate(raw):
        if not isinstance(pt, dict):
            raise ValueError(f"{context}[{i}]: expected a dict, got {type(pt)}")
        x = _require_float(pt, "x", context=f"{context}[{i}]")
        y = _require_float(pt, "y", context=f"{context}[{i}]")
        rows.append([x, y])

    return np.array(rows, dtype=np.float64) if rows else np.empty((0, 2), dtype=np.float64)


def _require_str(obj: dict, key: str, context: str) -> str:
    val = obj.get(key)
    if not isinstance(val, str):
        raise ValueError(f"{context}: '{key}' must be a string, got {type(val)}")
    return val


def _require_float(obj: dict, key: str, context: str) -> float:
    val = obj.get(key)
    if not isinstance(val, (int, float)):
        raise ValueError(f"{context}: '{key}' must be a number, got {type(val)}")
    return float(val)
