"""
outlier.py — Two-stage outlier pipeline for finger reach data.

Stage 1 (automatic)
    DBSCAN flags points that don't belong to any dense cluster.  Because the
    user taps with 5 fingers, stray touches from adjacent fingers land 30–80 mm
    away from the main cluster and are trivially caught here.

Stage 2 (interactive)
    A matplotlib window lets the operator confirm / restore flagged points and
    manually toggle any other point.  This handles the small number of
    legitimate edge cases that DBSCAN can't resolve.

Public API
----------
run_dbscan(finger_data)   -> (all_points, outlier_mask)
interactive_review(finger_data, all_points, outlier_mask)
    -> outlier_mask  (possibly updated)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from sklearn.cluster import DBSCAN

from polar_field_creator.config import (
    DBSCAN_EPS,
    DBSCAN_MIN_SAMPLES,
    EFFORT_MAP,
)

if TYPE_CHECKING:
    from polar_field_creator.loader import FingerData


# Colours used in the review plot
_DIFFICULTY_COLORS = {
    "easy":   "#2ecc71",   # green
    "medium": "#f39c12",   # amber
    "hard":   "#e74c3c",   # red
}
_OUTLIER_COLOR   = "#9b59b6"   # purple — flagged by DBSCAN
_RESTORED_COLOR  = "#1abc9c"   # teal  — manually restored
_REST_COLOR      = "#3498db"   # blue  — resting position


# ---------------------------------------------------------------------------
# Stage 1: DBSCAN
# ---------------------------------------------------------------------------

def run_dbscan(
    finger_data: "FingerData",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run DBSCAN on all sample points for this finger.

    Returns
    -------
    all_points : ndarray, shape (N, 2)
        All sample points concatenated (easy | medium | hard).
    all_efforts : ndarray, shape (N,)
        Corresponding effort values.
    outlier_mask : ndarray of bool, shape (N,)
        True  → DBSCAN flagged this point as noise (label == -1).
        False → point belongs to a cluster.
    """
    all_pts, all_efforts = finger_data.all_points_with_effort()

    if len(all_pts) == 0:
        return all_pts, all_efforts, np.array([], dtype=bool)

    db = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES)
    labels = db.fit_predict(all_pts)
    outlier_mask = labels == -1

    n_outliers = outlier_mask.sum()
    n_total    = len(all_pts)
    print(
        f"  [{finger_data.finger}] DBSCAN: {n_outliers}/{n_total} points flagged "
        f"as outliers ({100 * n_outliers / max(n_total, 1):.1f}%)"
    )

    return all_pts, all_efforts, outlier_mask


# ---------------------------------------------------------------------------
# Stage 2: Interactive review
# ---------------------------------------------------------------------------

def interactive_review(
    finger_data: "FingerData",
    all_points:  np.ndarray,
    all_efforts: np.ndarray,
    outlier_mask: np.ndarray,
) -> np.ndarray:
    """
    Open a matplotlib window for the operator to review DBSCAN decisions.

    Controls
    --------
    Left-click a point    Toggle its outlier status.
    Right-click           No action (reserved for future use).
    Close the window      Accept current state and continue.

    Returns the (possibly modified) outlier_mask.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(9, 9))
    fig.canvas.manager.set_window_title(
        f"Outlier Review — {finger_data.finger} finger  "
        "(left-click to toggle, close to accept)"
    )

    # Build per-point colour based on difficulty, then override outliers.
    point_colors = _effort_to_color(all_efforts)

    # We'll track the current outlier state in a mutable list so the
    # click handler can mutate it and update plot artists.
    state = {"mask": outlier_mask.copy()}

    # Render as a scatter.  We keep individual PathCollection artists so we
    # can update individual colours on click.
    scat = ax.scatter(
        all_points[:, 0], all_points[:, 1],
        c=_build_colors(point_colors, state["mask"]),
        s=40, zorder=3, picker=True, pickradius=6,
    )

    # Resting position
    ax.scatter(
        finger_data.rest_x, finger_data.rest_y,
        c=_REST_COLOR, s=150, marker="*", zorder=5,
        label="Resting position",
    )

    ax.set_aspect("equal")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(
        f"{finger_data.finger.capitalize()} finger — "
        f"{state['mask'].sum()} DBSCAN outliers (purple)\n"
        "Left-click a point to toggle; close window to continue."
    )

    # Legend
    legend_handles = [
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=_DIFFICULTY_COLORS[d], markersize=9, label=d.capitalize())
        for d in ("easy", "medium", "hard")
    ] + [
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=_OUTLIER_COLOR, markersize=9, label="DBSCAN outlier"),
        Line2D([0], [0], marker="*", color="w",
               markerfacecolor=_REST_COLOR, markersize=12, label="Rest position"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", fontsize=8)

    # --- Click handler ---
    def on_pick(event):
        if event.mouseevent.button != 1:   # left-click only
            return
        idx = event.ind[0]
        state["mask"][idx] = not state["mask"][idx]

        # Recolour
        scat.set_facecolors(_build_colors(point_colors, state["mask"]))
        ax.set_title(
            f"{finger_data.finger.capitalize()} finger — "
            f"{state['mask'].sum()} outliers marked\n"
            "Left-click to toggle; close window to continue."
        )
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("pick_event", on_pick)
    plt.tight_layout()
    plt.show()

    n_final = state["mask"].sum()
    n_auto  = outlier_mask.sum()
    delta   = int(n_final) - int(n_auto)
    sign    = "+" if delta >= 0 else ""
    print(
        f"  [{finger_data.finger}] Review done: "
        f"{n_final} outliers kept ({sign}{delta} vs DBSCAN)"
    )

    return state["mask"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _effort_to_color(efforts: np.ndarray) -> list[str]:
    """Map scalar effort values to hex colour strings."""
    inv = {v: k for k, v in EFFORT_MAP.items()}
    colors = []
    for e in efforts:
        # Round to nearest defined effort
        nearest = min(EFFORT_MAP.values(), key=lambda v: abs(v - e))
        diff = inv[nearest]
        colors.append(_DIFFICULTY_COLORS[diff])
    return colors


def _build_colors(base_colors: list[str], mask: np.ndarray) -> list[str]:
    """Override base colours with outlier colour where mask is True."""
    result = list(base_colors)
    for i, is_outlier in enumerate(mask):
        if is_outlier:
            result[i] = _OUTLIER_COLOR
    return result
