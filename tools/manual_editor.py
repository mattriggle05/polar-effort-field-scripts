#!/usr/bin/env python3
"""
tools/manual_editor.py — Standalone interactive point editor.

Run this script independently (before or after the main pipeline) to manually
correct samples that were cut off at the screen edge, to delete persistent
outliers that DBSCAN missed, or to add points the user was unable to register.

Usage
-----
    python tools/manual_editor.py <input.json> [--finger FINGER] [--output OUTPUT]

Controls
--------
  LEFT-CLICK on a point   Select it (shows its coordinates)
  DELETE / BACKSPACE       Delete the selected point
  D key                    Toggle the selected point's outlier flag
                           (keeps the point in the file but marks it excluded)
  A key                    Enter Add mode — next click places a new point
                           at that location with the currently selected difficulty
  M key                    Enter Move mode — next click on a point, then
                           drag to new position (for edge-shifted points)
  1 / 2 / 3               Set active difficulty (1=easy, 2=medium, 3=hard)
  S key                    Save the current state to the output file
  R key                    Reset all changes (reload from input)
  ESC                      Exit Add/Move mode

The file is saved as the same JSON format consumed by the main pipeline,
with an additional "excluded" list per finger that the pipeline honours.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ---------------------------------------------------------------------------
# Colour config (mirrors outlier.py for visual consistency)
# ---------------------------------------------------------------------------
DIFFICULTY_COLORS = {
    "easy":   "#2ecc71",
    "medium": "#f39c12",
    "hard":   "#e74c3c",
}
EXCLUDED_COLOR  = "#bdc3c7"   # grey — excluded / outlier
SELECTED_COLOR  = "#2980b9"   # bright blue — currently selected
REST_COLOR      = "#3498db"
EDGE_WARN_COLOR = "#e67e22"   # orange — likely edge-cut point

EDGE_THRESHOLD  = 5.0         # mm from data bbox edge that triggers a warning
DIFFICULTIES    = ["easy", "medium", "hard"]


# ---------------------------------------------------------------------------
# Internal point representation
# ---------------------------------------------------------------------------

class Point:
    __slots__ = ("x", "y", "difficulty", "excluded")

    def __init__(self, x: float, y: float, difficulty: str, excluded: bool = False):
        self.x          = x
        self.y          = y
        self.difficulty = difficulty
        self.excluded   = excluded

    def to_dict(self) -> dict:
        return {"x": round(self.x, 3), "y": round(self.y, 3)}


# ---------------------------------------------------------------------------
# Editor state for one finger
# ---------------------------------------------------------------------------

class FingerEditor:
    def __init__(self, finger_name: str, finger_json: dict):
        self.finger_name = finger_name
        self.rest_x: float = finger_json["x"]
        self.rest_y: float = finger_json["y"]

        self.points: list[Point] = []
        reach = finger_json.get("reach", {})
        excluded_set: set[tuple[float, float, str]] = {
            (e["x"], e["y"], e["difficulty"])
            for e in finger_json.get("excluded", [])
        }

        for difficulty in DIFFICULTIES:
            for pt_dict in reach.get(difficulty, []):
                x, y = pt_dict["x"], pt_dict["y"]
                excl = (x, y, difficulty) in excluded_set
                self.points.append(Point(x, y, difficulty, excl))

    def to_json(self) -> dict:
        """Serialise back to the wire format."""
        reach: dict[str, list[dict]] = {d: [] for d in DIFFICULTIES}
        excluded: list[dict] = []
        for pt in self.points:
            reach[pt.difficulty].append(pt.to_dict())
            if pt.excluded:
                excluded.append({**pt.to_dict(), "difficulty": pt.difficulty})
        return {
            "finger": self.finger_name,
            "x": self.rest_x,
            "y": self.rest_y,
            "reach": reach,
            "excluded": excluded,
        }

    def _edge_bbox(self) -> tuple[float, float, float, float]:
        xs = [p.x for p in self.points]
        ys = [p.y for p in self.points]
        return min(xs), max(xs), min(ys), max(ys)

    def is_edge_cut(self, pt: Point) -> bool:
        """Heuristic: point is within EDGE_THRESHOLD mm of the data bbox edge."""
        x_min, x_max, y_min, y_max = self._edge_bbox()
        return (
            abs(pt.x - x_min) < EDGE_THRESHOLD or
            abs(pt.x - x_max) < EDGE_THRESHOLD or
            abs(pt.y - y_min) < EDGE_THRESHOLD or
            abs(pt.y - y_max) < EDGE_THRESHOLD
        )


# ---------------------------------------------------------------------------
# Main editor window
# ---------------------------------------------------------------------------

class ManualEditor:
    def __init__(self, input_path: Path, finger_name: str, output_path: Path):
        self.input_path  = input_path
        self.output_path = output_path

        with input_path.open(encoding="utf-8") as fh:
            self.raw_data: dict = json.load(fh)

        # Find the requested finger (case-insensitive)
        key = self._find_finger_key(finger_name)
        self.finger_editor = FingerEditor(key, self.raw_data[key])
        self._finger_key   = key

        # UI state
        self.selected_idx:   Optional[int] = None
        self.mode:           str = "normal"   # "normal" | "add" | "move_select" | "move_drag"
        self.active_diff:    str = "easy"
        self.move_start_idx: Optional[int] = None

        self._build_figure()

    def _find_finger_key(self, finger_name: str) -> str:
        for k, v in self.raw_data.items():
            if v.get("finger", k).lower() == finger_name.lower():
                return k
        available = [v.get("finger", k) for k, v in self.raw_data.items()]
        raise ValueError(
            f"Finger '{finger_name}' not found.  Available: {available}"
        )

    # ------------------------------------------------------------------
    # Figure construction
    # ------------------------------------------------------------------

    def _build_figure(self):
        self.fig, self.ax = plt.subplots(figsize=(10, 10))
        self.fig.canvas.manager.set_window_title(
            f"Manual Editor — {self.finger_editor.finger_name}  |  {self.input_path.name}"
        )
        self._draw_all()
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.fig.canvas.mpl_connect("key_press_event",    self._on_key)
        self._update_status()
        plt.tight_layout()

    def _draw_all(self):
        self.ax.cla()
        fe = self.finger_editor
        pts = fe.points

        # Draw each point
        for i, pt in enumerate(pts):
            is_selected  = (i == self.selected_idx)
            is_edge_warn = fe.is_edge_cut(pt) and not pt.excluded

            color = EXCLUDED_COLOR if pt.excluded else DIFFICULTY_COLORS[pt.difficulty]
            edge  = SELECTED_COLOR if is_selected else (EDGE_WARN_COLOR if is_edge_warn else "white")
            lw    = 2.5 if (is_selected or is_edge_warn) else 0.5
            size  = 60  if is_selected else 35

            self.ax.scatter(pt.x, pt.y, c=color, s=size,
                            edgecolors=edge, linewidths=lw, zorder=3)

        # Resting position
        self.ax.scatter(fe.rest_x, fe.rest_y, c=REST_COLOR, s=180,
                        marker="*", zorder=5, label="Rest")

        # Legend
        patches = [
            mpatches.Patch(color=DIFFICULTY_COLORS[d], label=d.capitalize())
            for d in DIFFICULTIES
        ] + [
            mpatches.Patch(color=EXCLUDED_COLOR,   label="Excluded"),
            mpatches.Patch(color=EDGE_WARN_COLOR,  label="Possible edge-cut"),
        ]
        self.ax.legend(handles=patches, loc="upper left", fontsize=8)
        self.ax.set_aspect("equal")
        self.ax.set_xlabel("x (mm)")
        self.ax.set_ylabel("y (mm)")
        self.fig.canvas.draw_idle()

    def _update_status(self):
        fe   = self.finger_editor
        n    = len(fe.points)
        excl = sum(1 for p in fe.points if p.excluded)
        edge = sum(1 for p in fe.points if fe.is_edge_cut(p) and not p.excluded)

        sel_info = ""
        if self.selected_idx is not None:
            p = fe.points[self.selected_idx]
            sel_info = (
                f"  |  Selected [{self.selected_idx}]: "
                f"({p.x:.1f}, {p.y:.1f}) {p.difficulty}"
                + ("  [EXCLUDED]" if p.excluded else "")
                + ("  ⚠ EDGE-CUT?" if fe.is_edge_cut(p) and not p.excluded else "")
            )

        mode_info = {
            "normal":      "",
            "add":         f"  |  ADD MODE  (difficulty: {self.active_diff})  — click to place",
            "move_select": "  |  MOVE MODE — click the point to move",
            "move_drag":   "  |  MOVE MODE — click the destination",
        }[self.mode]

        title = (
            f"{fe.finger_name.capitalize()}  |  "
            f"{n} pts  ({excl} excluded, {edge} possible edge-cut)"
            f"{sel_info}{mode_info}\n"
            "Keys: A=add  M=move  D=toggle-exclude  Del=delete  1/2/3=difficulty  S=save  R=reset  ESC=cancel"
        )
        self.ax.set_title(title, fontsize=8)
        self.fig.canvas.draw_idle()

    # ------------------------------------------------------------------
    # Event handlers
    # ------------------------------------------------------------------

    def _nearest_point(self, x: float, y: float, threshold: float = 4.0) -> Optional[int]:
        """Return index of nearest point within *threshold* mm, or None."""
        fe = self.finger_editor
        if not fe.points:
            return None
        xs = np.array([p.x for p in fe.points])
        ys = np.array([p.y for p in fe.points])
        dists = np.hypot(xs - x, ys - y)
        idx   = int(np.argmin(dists))
        return idx if dists[idx] <= threshold else None

    def _on_click(self, event):
        if event.inaxes is not self.ax or event.xdata is None:
            return
        cx, cy = event.xdata, event.ydata

        if self.mode == "add":
            self.finger_editor.points.append(
                Point(cx, cy, self.active_diff, excluded=False)
            )
            self.selected_idx = len(self.finger_editor.points) - 1
            self.mode = "normal"
            self._draw_all()
            self._update_status()
            return

        if self.mode == "move_select":
            idx = self._nearest_point(cx, cy)
            if idx is not None:
                self.move_start_idx = idx
                self.mode = "move_drag"
            self._update_status()
            return

        if self.mode == "move_drag":
            if self.move_start_idx is not None:
                p = self.finger_editor.points[self.move_start_idx]
                p.x = round(cx, 2)
                p.y = round(cy, 2)
                self.selected_idx   = self.move_start_idx
                self.move_start_idx = None
                self.mode = "normal"
                self._draw_all()
            self._update_status()
            return

        # Normal mode: select nearest
        idx = self._nearest_point(cx, cy)
        self.selected_idx = idx
        self._draw_all()
        self._update_status()

    def _on_key(self, event):
        key = event.key

        if key == "escape":
            self.mode           = "normal"
            self.move_start_idx = None
            self._update_status()

        elif key in ("delete", "backspace"):
            if self.selected_idx is not None:
                self.finger_editor.points.pop(self.selected_idx)
                self.selected_idx = None
                self._draw_all()
                self._update_status()

        elif key == "d":
            if self.selected_idx is not None:
                p = self.finger_editor.points[self.selected_idx]
                p.excluded = not p.excluded
                self._draw_all()
                self._update_status()

        elif key == "a":
            self.mode = "add"
            self._update_status()

        elif key == "m":
            self.mode = "move_select"
            self._update_status()

        elif key == "1":
            self.active_diff = "easy"
            self._update_status()

        elif key == "2":
            self.active_diff = "medium"
            self._update_status()

        elif key == "3":
            self.active_diff = "hard"
            self._update_status()

        elif key == "s":
            self._save()

        elif key == "r":
            self._reset()

    # ------------------------------------------------------------------
    # I/O
    # ------------------------------------------------------------------

    def _save(self):
        updated = dict(self.raw_data)
        updated[self._finger_key] = self.finger_editor.to_json()
        with self.output_path.open("w", encoding="utf-8") as fh:
            json.dump(updated, fh, indent=2)
        print(f"Saved → {self.output_path}")
        self._update_status()

    def _reset(self):
        with self.input_path.open(encoding="utf-8") as fh:
            self.raw_data = json.load(fh)
        key = self._finger_key
        self.finger_editor = FingerEditor(key, self.raw_data[key])
        self.selected_idx  = None
        self.mode          = "normal"
        self._draw_all()
        self._update_status()

    def run(self):
        plt.show()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Interactive point editor for polar-field reach data."
    )
    parser.add_argument("input", type=Path, help="Input JSON file")
    parser.add_argument(
        "--finger", "-f",
        default=None,
        help="Finger to edit (default: first finger in file)",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=None,
        help="Output JSON file (default: input file, i.e. edit in place)",
    )
    args = parser.parse_args()

    input_path  = args.input
    output_path = args.output or input_path

    if not input_path.exists():
        print(f"ERROR: {input_path} not found", file=sys.stderr)
        sys.exit(1)

    # Default finger: first one found
    if args.finger is None:
        with input_path.open(encoding="utf-8") as fh:
            raw = json.load(fh)
        finger_name = next(iter(raw.values())).get("finger", next(iter(raw.keys())))
        print(f"No --finger specified; defaulting to '{finger_name}'")
    else:
        finger_name = args.finger

    editor = ManualEditor(input_path, finger_name, output_path)
    editor.run()


if __name__ == "__main__":
    main()
