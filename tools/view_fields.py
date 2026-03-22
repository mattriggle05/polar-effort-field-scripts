#!/usr/bin/env python3
"""
tools/view_fields.py — Visualise the exported effort fields.

Usage
-----
    # View all fingers from a session
    python tools/view_fields.py output/

    # View a single finger
    python tools/view_fields.py output/ --finger pinky

    # Overlay the original sample points for comparison
    python tools/view_fields.py output/ --samples data/session.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from mpl_toolkits.axes_grid1 import make_axes_locatable


DIFFICULTY_COLORS = {
    "easy":   "#2ecc71",
    "medium": "#f39c12",
    "hard":   "#e74c3c",
}
REST_COLOR = "#ffffff"


def load_field(output_dir: Path, finger: str) -> tuple[np.ndarray, dict]:
    json_path = output_dir / f"{finger}.json"
    bin_path  = output_dir / f"{finger}.bin"

    if not json_path.exists():
        raise FileNotFoundError(f"No metadata found: {json_path}")
    if not bin_path.exists():
        raise FileNotFoundError(f"No binary found: {bin_path}")

    with json_path.open() as f:
        meta = json.load(f)

    grid = np.fromfile(bin_path, dtype="float32").reshape(meta["height"], meta["width"])
    return grid, meta


def load_samples(session_path: Path, finger: str) -> tuple[dict, float, float] | None:
    with session_path.open() as f:
        session = json.load(f)
    for key, val in session.items():
        if val.get("finger", key) == finger:
            return val["reach"], val["x"], val["y"]
    return None


def plot_field(
    ax: plt.Axes,
    grid: np.ndarray,
    meta: dict,
    samples: tuple | None,
    title: str,
):
    ox  = meta["origin_x"]
    oy  = meta["origin_y"]
    res = meta["resolution"]
    w   = meta["width"]
    h   = meta["height"]

    # Extent for imshow: [left, right, bottom, top] in mm
    extent = [ox, ox + w * res, oy + h * res, oy]

    # Effort field — green (easy=0) → yellow → red (hard=1)
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "effort", ["#2ecc71", "#f1c40f", "#e74c3c"]
    )
    im = ax.imshow(
        grid, cmap=cmap, vmin=0.0, vmax=1.0,
        extent=extent, origin="upper", aspect="equal", alpha=0.85,
    )

    # Colorbar
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="4%", pad=0.08)
    cb  = plt.colorbar(im, cax=cax)
    cb.set_label("Effort  (0 = easy, 1 = hard)", fontsize=8)
    cb.set_ticks([0, 0.5, 1.0])
    cb.set_ticklabels(["easy", "medium", "hard"])

    # Sample point overlay
    if samples is not None:
        reach, rest_x, rest_y = samples
        for difficulty, color in DIFFICULTY_COLORS.items():
            pts = reach.get(difficulty, [])
            if pts:
                xs = [p["x"] for p in pts]
                ys = [p["y"] for p in pts]
                ax.scatter(xs, ys, c=color, s=18, zorder=4,
                           edgecolors="white", linewidths=0.4,
                           label=difficulty.capitalize())
        # Resting position
        ax.scatter(rest_x, rest_y, c=REST_COLOR, s=120, marker="*",
                   zorder=5, edgecolors="#2c3e50", linewidths=1,
                   label="Rest")
        ax.legend(loc="upper left", fontsize=7, framealpha=0.7)

    ax.set_title(title, fontsize=10)
    ax.set_xlabel("x (mm)", fontsize=8)
    ax.set_ylabel("y (mm)", fontsize=8)
    ax.tick_params(labelsize=7)


def main():
    parser = argparse.ArgumentParser(description="View exported polar effort fields.")
    parser.add_argument("output_dir", type=Path, help="Directory containing .bin/.json files")
    parser.add_argument("--finger", "-f", default=None,
                        help="Show only this finger (default: all)")
    parser.add_argument("--samples", "-s", type=Path, default=None,
                        help="Overlay original sample points from this session JSON")
    args = parser.parse_args()

    output_dir: Path = args.output_dir
    if not output_dir.exists():
        print(f"ERROR: {output_dir} does not exist", file=sys.stderr)
        sys.exit(1)

    # Discover fingers to show
    if args.finger:
        fingers = [args.finger]
    else:
        session_index = output_dir / "session.json"
        if session_index.exists():
            with session_index.open() as f:
                idx = json.load(f)
            fingers = idx.get("fingers", [])
        else:
            fingers = [p.stem for p in output_dir.glob("*.bin")]

    if not fingers:
        print("No fields found.", file=sys.stderr)
        sys.exit(1)

    n = len(fingers)
    fig, axes = plt.subplots(
        1, n,
        figsize=(6 * n, 6),
        squeeze=False,
    )
    fig.suptitle("Polar Effort Fields", fontsize=13, fontweight="bold", y=1.01)

    for i, finger in enumerate(fingers):
        try:
            grid, meta = load_field(output_dir, finger)
        except FileNotFoundError as e:
            print(f"WARNING: {e}", file=sys.stderr)
            continue

        samples = None
        if args.samples:
            samples = load_samples(args.samples, finger)

        plot_field(
            axes[0][i], grid, meta, samples,
            title=f"{finger.capitalize()} finger",
        )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
