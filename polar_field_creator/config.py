"""
Central configuration for the polar field creator pipeline.

All physical units are millimetres unless noted otherwise.
"""

# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------

GRID_RESOLUTION: float = 1.0
"""Output grid cell size in mm.  1 mm gives ~19 cells per standard 19.05 mm
keycap pitch — enough sub-key precision without wasting CUDA memory."""

GRID_PADDING: float = 15.0
"""Extra space around the bounding box of all sample points."""

# ---------------------------------------------------------------------------
# Center fill
# ---------------------------------------------------------------------------

CENTER_RADIUS: float = 8.0
"""Radius (mm) around the finger's resting position that is unconditionally
treated as effort = 0.0.  The app never collects samples there because the
finger starts there, so we synthesise them."""

CENTER_SYNTHETIC_SPACING: float = 2.0
"""Grid spacing for synthetic center-fill points (mm)."""

# ---------------------------------------------------------------------------
# Effort levels
# ---------------------------------------------------------------------------

EFFORT_MAP: dict[str, float] = {
    "easy":   0.0,
    "medium": 0.5,
    "hard":   1.0,
}

# ---------------------------------------------------------------------------
# Deduplication / binning
# ---------------------------------------------------------------------------

DEDUP_BIN_SIZE: float = 2.0
"""Resolution (mm) used when collapsing near-duplicate sample points.
Points that fall in the same bin keep the *minimum* (easiest) effort value,
resolving the overlap problem where a user taps a medium zone that they
already covered in an easy pass."""

# ---------------------------------------------------------------------------
# Outlier detection (DBSCAN)
# ---------------------------------------------------------------------------

DBSCAN_EPS: float = 15.0
"""Neighbourhood radius (mm) for DBSCAN.  A standard key pitch is 19 mm, so
15 mm catches stray touches from adjacent fingers while tolerating the natural
spread of legitimate reach data."""

DBSCAN_MIN_SAMPLES: int = 3
"""Minimum cluster size.  Small: we want to flag isolated strays, not
penalise sparse-but-real data at the extremes of reach."""

# ---------------------------------------------------------------------------
# Interpolation
# ---------------------------------------------------------------------------

RBF_KERNEL: str = "thin_plate_spline"
"""scipy.interpolate.RBFInterpolator kernel.  Thin-plate spline is C² smooth,
needs no shape parameter, and extrapolates conservatively — good for effort
fields where unknown territory should trend toward hard rather than wild."""

RBF_SMOOTHING: float = 0.1
"""RBF smoothing factor (λ).  0 = exact interpolation.  A small value lets
the surface relax slightly through noisy sample points."""

GAUSS_SIGMA: float = 2.0
"""Standard deviation (grid cells) for the final Gaussian blur pass.
Smooths out remaining interpolation artefacts.  At 1 mm/cell, 2 cells ≈ 2 mm,
well below a keycap width."""

# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

DTYPE = "float32"
"""Binary export dtype.  Matches CUDA float on all modern hardware."""
