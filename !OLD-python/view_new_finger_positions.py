import numpy as np
import json
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D

# --- load data ---
with open("data/new_finger_positions.json") as f:
    data = json.load(f)

EFFORT_COLORS = {
    "easy":   "#2ecc71",   # green
    "medium": "#f39c12",   # orange
    "hard":   "#e74c3c",   # red
}

EFFORT_ALPHA = {
    "easy":   0.5,
    "medium": 0.4,
    "hard":   0.35,
}

FINGER_ORDER = ["thumb", "index", "middle", "ring", "pinky"]
fingers = {name: data[name] for name in FINGER_ORDER if name in data}

# ------------------------------------------------------------------ #
#  Figure 1: all fingers overlaid in one shared coordinate space
# ------------------------------------------------------------------ #
fig1, ax1 = plt.subplots(figsize=(12, 10))
ax1.set_title("Right Hand — All Fingers Reach Data (shared space)", fontsize=13)
ax1.set_xlabel("x (mm)")
ax1.set_ylabel("y (mm)")
ax1.set_aspect("equal")
ax1.grid(True, alpha=0.3)
ax1.axhline(0, color="gray", linewidth=0.5)
ax1.axvline(0, color="gray", linewidth=0.5)

finger_colors = {
    "thumb":  "#9b59b6",
    "index":  "#3498db",
    "middle": "#1abc9c",
    "ring":   "#e67e22",
    "pinky":  "#e74c3c",
}

for name, fdata in fingers.items():
    color = finger_colors[name]
    rx, ry = fdata["x"], fdata["y"]

    for level in ["hard", "medium", "easy"]:
        pts = fdata["reach"][level]
        xs = [p["x"] for p in pts]
        ys = [p["y"] for p in pts]
        ax1.scatter(xs, ys,
                    c=EFFORT_COLORS[level],
                    alpha=EFFORT_ALPHA[level],
                    s=18, linewidths=0)

    # rest position marker
    ax1.plot(rx, ry, "o", color=color, markersize=10, zorder=5)
    ax1.annotate(name, xy=(rx, ry), xytext=(4, 4),
                 textcoords="offset points", fontsize=9,
                 color=color, fontweight="bold")

# legend
legend_elements = [
    Line2D([0],[0], marker="o", color="w", markerfacecolor=EFFORT_COLORS["easy"],   markersize=9, label="easy reach"),
    Line2D([0],[0], marker="o", color="w", markerfacecolor=EFFORT_COLORS["medium"], markersize=9, label="medium reach"),
    Line2D([0],[0], marker="o", color="w", markerfacecolor=EFFORT_COLORS["hard"],   markersize=9, label="hard reach"),
] + [
    Line2D([0],[0], marker="o", color="w", markerfacecolor=finger_colors[n], markersize=9, label=n)
    for n in FINGER_ORDER if n in fingers
]
ax1.legend(handles=legend_elements, loc="upper right", fontsize=8)


# ------------------------------------------------------------------ #
#  Figure 2: one subplot per finger, finger-relative coordinates
# ------------------------------------------------------------------ #
n_fingers = len(fingers)
fig2, axes = plt.subplots(1, n_fingers, figsize=(4 * n_fingers, 5))
fig2.suptitle("Right Hand — Per-Finger Reach (finger-relative coordinates)", fontsize=13)

for ax, (name, fdata) in zip(axes, fingers.items()):
    rx, ry = fdata["x"], fdata["y"]
    ax.set_title(name, fontsize=11, color=finger_colors[name], fontweight="bold")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.axvline(0, color="gray", linewidth=0.5)

    for level in ["hard", "medium", "easy"]:
        pts = fdata["reach"][level]
        # subtract rest position so finger is at origin
        xs = [p["x"] - rx for p in pts]
        ys = [p["y"] - ry for p in pts]
        ax.scatter(xs, ys,
                   c=EFFORT_COLORS[level],
                   alpha=EFFORT_ALPHA[level],
                   s=18, linewidths=0,
                   label=level)

    # rest position at origin
    ax.plot(0, 0, "k+", markersize=14, markeredgewidth=2, zorder=5)

    # annotate extents
    all_pts = (fdata["reach"]["easy"] +
               fdata["reach"]["medium"] +
               fdata["reach"]["hard"])
    all_xs = [p["x"] - rx for p in all_pts]
    all_ys = [p["y"] - ry for p in all_pts]
    margin = 5
    ax.set_xlim(min(all_xs) - margin, max(all_xs) + margin)
    ax.set_ylim(min(all_ys) - margin, max(all_ys) + margin)

    ax.set_xlabel("dx (mm)", fontsize=8)
    ax.set_ylabel("dy (mm)", fontsize=8)

axes[0].legend(fontsize=7, loc="upper left")

# ------------------------------------------------------------------ #
#  Figure 3: point counts and reach radius summary per finger
# ------------------------------------------------------------------ #
fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(12, 5))
fig3.suptitle("Right Hand — Reach Data Summary", fontsize=13)

names = list(fingers.keys())
counts = {level: [] for level in ["easy", "medium", "hard"]}
max_radii = {level: [] for level in ["easy", "medium", "hard"]}

for name, fdata in fingers.items():
    rx, ry = fdata["x"], fdata["y"]
    for level in ["easy", "medium", "hard"]:
        pts = fdata["reach"][level]
        counts[level].append(len(pts))
        if pts:
            radii = [np.sqrt((p["x"]-rx)**2 + (p["y"]-ry)**2) for p in pts]
            max_radii[level].append(max(radii))
        else:
            max_radii[level].append(0)

x = np.arange(len(names))
width = 0.28

for i, level in enumerate(["easy", "medium", "hard"]):
    ax3a.bar(x + i*width, counts[level], width,
             color=EFFORT_COLORS[level], label=level, alpha=0.8)
    ax3b.bar(x + i*width, max_radii[level], width,
             color=EFFORT_COLORS[level], label=level, alpha=0.8)

ax3a.set_title("Sample count per finger per effort level")
ax3a.set_xticks(x + width)
ax3a.set_xticklabels(names)
ax3a.set_ylabel("number of points")
ax3a.legend()

ax3b.set_title("Max reach radius per finger per effort level (mm)")
ax3b.set_xticks(x + width)
ax3b.set_xticklabels(names)
ax3b.set_ylabel("radius (mm)")
ax3b.legend()

plt.tight_layout()
plt.show()