#!/usr/bin/env python3
"""
main.py — Polar field creator pipeline.

Usage
-----
    python main.py <input.json> [options]

Options
    --output-dir DIR    Where to write .bin and .json files  [default: ./output]
    --fingers F [F …]   Process only the listed fingers      [default: all]
    --no-review         Skip the interactive outlier review  [default: show it]
    --hand HAND         Which hand (right / left)            [default: right]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run(
    input_path:  Path,
    output_dir:  Path,
    fingers:     list[str] | None,
    interactive: bool,
    hand:        str,
) -> None:
    from polar_field_creator.loader       import load_session
    from polar_field_creator.outlier      import run_dbscan, interactive_review
    from polar_field_creator.interpolator import build_effort_field
    from polar_field_creator.exporter     import export_field, export_session_index

    print(f"\n{'='*60}")
    print(f" Polar Field Creator")
    print(f" Input : {input_path}")
    print(f" Output: {output_dir}")
    print(f"{'='*60}\n")

    # 1. Load
    print("► Loading session …")
    session = load_session(input_path)

    if fingers:
        missing = set(fingers) - set(session.keys())
        if missing:
            print(f"ERROR: unknown fingers: {missing}", file=sys.stderr)
            sys.exit(1)
        session = {k: v for k, v in session.items() if k in fingers}

    print(f"  Fingers in session: {list(session.keys())}\n")

    fields = []

    for finger_name, finger_data in session.items():
        print(f"► Processing: {finger_name}")

        # 2. Outlier detection
        all_points, all_efforts, outlier_mask = run_dbscan(finger_data)

        if len(all_points) == 0:
            print(f"  [{finger_name}] No sample points — skipping.\n")
            continue

        # 3. Interactive review (optional)
        if interactive:
            outlier_mask = interactive_review(
                finger_data, all_points, all_efforts, outlier_mask
            )

        # 4. Interpolation
        field = build_effort_field(
            finger_data, outlier_mask, all_points, all_efforts
        )
        fields.append(field)

        # 5. Export
        export_field(field, output_dir, hand=hand)
        print()

    # 6. Session index
    if fields:
        export_session_index(fields, output_dir, hand=hand)

    print(f"\n✓ Done — {len(fields)} field(s) written to {output_dir}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Build per-finger polar effort fields from reach samples."
    )
    parser.add_argument(
        "input",
        type=Path,
        help="JSON file produced by the resting-position measurer app",
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=Path,
        default=Path("output"),
        help="Directory for .bin and .json output files (created if absent)",
    )
    parser.add_argument(
        "--fingers", "-f",
        nargs="+",
        default=None,
        metavar="FINGER",
        help="Restrict processing to these fingers (e.g. --fingers pinky ring)",
    )
    parser.add_argument(
        "--no-review",
        action="store_true",
        help="Skip the interactive matplotlib outlier-review step",
    )
    parser.add_argument(
        "--hand",
        default="right",
        choices=["right", "left"],
        help="Which hand this session belongs to (default: right)",
    )

    args = parser.parse_args()

    if not args.input.exists():
        print(f"ERROR: {args.input} not found", file=sys.stderr)
        sys.exit(1)

    run(
        input_path  = args.input,
        output_dir  = args.output_dir,
        fingers     = args.fingers,
        interactive = not args.no_review,
        hand        = args.hand,
    )


if __name__ == "__main__":
    main()
