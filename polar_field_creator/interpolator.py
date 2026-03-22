"""
interpolator.py — Build a dense effort field from sparse labelled samples.

Pipeline
--------
1. Inject synthetic effort=0.0 points at the resting position (center fill).
   The app never records samples there, but it is trivially easy.
2. Remove outliers (boolean mask from the outlier step).
3. Bin points to DEDUP_BIN_SIZE grid and keep the *minimum* effort per bin.
   This resolves overlapping difficulty labels: if a medium-rated point lands
   in a region the user already covered as easy, easy wins.
4. RBF-interpolate onto the 1 mm output grid.
5. Clamp → Gaussian blur → clamp again.

Public API
----------
build_effort_field(finger_data, outlier_mask) -> EffortField
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import gaussian_filter

from polar_field_creator.config import (
    CENTER_RADIUS,
    CENTER_SYNTHETIC_SPACING,
    DEDUP_BIN_SIZE,
    DTYPE,
    GAUSS_SIGMA,
    GRID_PADDING,
    GRID_RESOLUTION,
    RBF_KERNEL,
    RBF_SMOOTHING,
)

if TYPE_CHECKING:
    from polar_field_creator.loader import FingerData


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class EffortField:
    """A 2-D effort grid for one finger."""

    finger: str

    grid: np.ndarray
    """2-D float32 array, shape (height, width). Row-major: grid[row, col]
    corresponds to y = origin_y + row * resolution,
                       x = origin_x + col * resolution."""

    origin_x: float
    origin_y: float
    """World-space mm coordinates of the top-left corner of grid[0, 0]."""

    resolution: float
    """Cell size in mm (always equal to GRID_RESOLUTION from config)."""

    @property
    def width(self) -> int:
        return self.grid.shape[1]

    @property
    def height(self) -> int:
        return self.grid.shape[0]

    def world_to_cell(self, x: float, y: float) -> tuple[int, int]:
        """Convert world-space mm → (row, col) grid indices (nearest)."""
        col = round((x - self.origin_x) / self.resolution)
        row = round((y - self.origin_y) / self.resolution)
        return row, col

    def cell_to_world(self, row: int, col: int) -> tuple[float, float]:
        """Convert grid indices → world-space mm (cell centre)."""
        x = self.origin_x + col * self.resolution
        y = self.origin_y + row * self.resolution
        return x, y


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def build_effort_field(
    finger_data: "FingerData",
    outlier_mask: np.ndarray,
    all_points:   np.ndarray,
    all_efforts:  np.ndarray,
) -> EffortField:
    """
    Full interpolation pipeline for one finger.

    Parameters
    ----------
    finger_data   : loaded FingerData object (provides resting position)
    outlier_mask  : bool (N,) — True = exclude this point
    all_points    : (N, 2) — all sample points (easy | medium | hard, concatenated)
    all_efforts   : (N,)   — matching effort values
    """
    rest = np.array([finger_data.rest_x, finger_data.rest_y])

    # ------------------------------------------------------------------
    # 1. Remove outliers from the user-supplied samples
    # ------------------------------------------------------------------
    clean_pts    = all_points[~outlier_mask]
    clean_effort = all_efforts[~outlier_mask]

    # ------------------------------------------------------------------
    # 2. Inject synthetic center-fill points
    # ------------------------------------------------------------------
    synth_pts, synth_effort = _make_center_fill(rest, CENTER_RADIUS, CENTER_SYNTHETIC_SPACING)
    pts    = np.vstack([clean_pts,    synth_pts])
    effort = np.concatenate([clean_effort, synth_effort])

    # ------------------------------------------------------------------
    # 3. Deduplication: bin → keep minimum effort per bin
    # ------------------------------------------------------------------
    pts, effort = _deduplicate(pts, effort, DEDUP_BIN_SIZE)

    # ------------------------------------------------------------------
    # 4. Define the output grid
    # ------------------------------------------------------------------
    x_min = pts[:, 0].min() - GRID_PADDING
    x_max = pts[:, 0].max() + GRID_PADDING
    y_min = pts[:, 1].min() - GRID_PADDING
    y_max = pts[:, 1].max() + GRID_PADDING

    xs = np.arange(x_min, x_max + GRID_RESOLUTION, GRID_RESOLUTION)
    ys = np.arange(y_min, y_max + GRID_RESOLUTION, GRID_RESOLUTION)
    grid_x, grid_y = np.meshgrid(xs, ys)   # shape (H, W)

    query_pts = np.column_stack([grid_x.ravel(), grid_y.ravel()])

    # ------------------------------------------------------------------
    # 5. RBF interpolation
    # ------------------------------------------------------------------
    print(f"  [{finger_data.finger}] RBF interpolation: "
          f"{len(pts)} control points → {len(query_pts)} grid cells …", end=" ", flush=True)

    rbf = RBFInterpolator(
        pts, effort,
        kernel=RBF_KERNEL,
        smoothing=RBF_SMOOTHING,
    )
    raw_field = rbf(query_pts).reshape(grid_x.shape)
    print("done")

    # ------------------------------------------------------------------
    # 6. Post-process: clamp → Gaussian blur → clamp
    # ------------------------------------------------------------------
    raw_field = np.clip(raw_field, 0.0, 1.0)
    raw_field = gaussian_filter(raw_field, sigma=GAUSS_SIGMA)
    raw_field = np.clip(raw_field, 0.0, 1.0)

    return EffortField(
        finger    = finger_data.finger,
        grid      = raw_field.astype(DTYPE),
        origin_x  = float(x_min),
        origin_y  = float(y_min),
        resolution= GRID_RESOLUTION,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_center_fill(
    rest: np.ndarray,
    radius: float,
    spacing: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate a disk of synthetic effort=0.0 points centred on *rest*.

    These substitute for the samples the app cannot record because the finger
    starts exactly at the resting position.
    """
    offsets = np.arange(-radius, radius + spacing, spacing)
    gx, gy = np.meshgrid(offsets, offsets)
    mask = gx**2 + gy**2 <= radius**2
    local_pts = np.column_stack([gx[mask], gy[mask]])
    world_pts = local_pts + rest
    efforts   = np.zeros(len(world_pts), dtype=np.float64)
    return world_pts, efforts


def _deduplicate(
    pts:    np.ndarray,
    effort: np.ndarray,
    bin_size: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Snap points to a coarse grid of *bin_size* mm and keep the minimum
    (easiest) effort in each occupied cell.

    This resolves the overlap problem: if the user marked a location as both
    easy (in one pass) and medium (in another), we honour the easier rating.
    """
    bin_indices = np.floor(pts / bin_size).astype(np.int64)

    # Dict: bin_key → minimum effort seen so far
    best: dict[tuple[int, int], tuple[float, int]] = {}
    for i, (bx, by) in enumerate(bin_indices):
        key = (int(bx), int(by))
        e   = float(effort[i])
        if key not in best or e < best[key][0]:
            best[key] = (e, i)

    kept_indices = [idx for _, idx in best.values()]
    kept_indices.sort()

    # Recentre each kept point to its bin centre for a cleaner control grid
    kept_pts    = pts[kept_indices]
    kept_effort = effort[kept_indices]

    return kept_pts, kept_effort
