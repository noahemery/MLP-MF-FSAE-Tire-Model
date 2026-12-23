"""Draw docs/overview.png for the README.

    python docs/plot_readme.py

The curves come from tire_predict.py. The errors are the leave-one-tire-out
results recorded in NEXT_STEPS.md.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import tire_predict as tp

INK, SOFT, GRID, OTHER, BLUE = "#14213D", "#51607A", "#E3E8F1", "#A9B6CE", "#0033A0"
TIRE = "16.0X7.5-10 R20 7.0"
LOADS = {400: "#8FA8E0", 700: "#4F74C8", 1000: BLUE}
FAMILIES = ["Side", "Drive and brake", "Combined, drive", "Combined, side"]
IGNORES_SIZE = [128, 194, 204, 176]
NETWORK = [157, 201, 150, 270]

plt.rcParams.update({"font.size": 12, "text.color": INK, "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": GRID})
fig, (curve, bars) = plt.subplots(2, 1, figsize=(11, 8.4))

angle = np.linspace(0, 12, 200)
for load, color in LOADS.items():
    force = tp.lateral_force(F_z=load, slip_angle_deg=angle, camber_deg=0, tire=TIRE)
    curve.plot(angle, force, color=color, lw=2.4)
    curve.annotate(f"{load} N load", (12, force[-1]), xytext=(8, 0), textcoords="offset points", va="center")
curve.set_title("Side force (N) as the tire turns away from its path, for the car's own tire", loc="left", weight="bold")
curve.set_xlabel("Slip angle (degrees)")
curve.set_xlim(0, 12)
curve.set_ylim(0, None)
curve.grid(axis="y", color=GRID)

x = np.arange(4)
for shift, values, color, name in [(-0.18, IGNORES_SIZE, OTHER, "Ignores tire size"), (0.18, NETWORK, BLUE, "Neural network using tire size")]:
    drawn = bars.bar(x + shift, values, width=0.33, color=color, label=name)
    bars.bar_label(drawn, padding=3, color=INK, fontsize=11)
bars.set_title("Average error (N, root mean square) on a tire the model never saw. Lower is better.", loc="left", weight="bold")
bars.set_xticks(x, FAMILIES)
bars.set_yticks([])
bars.set_ylim(0, 330)
bars.legend(loc="upper left", frameon=False, ncols=2, borderaxespad=0)

for ax in (curve, bars):
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
fig.tight_layout(h_pad=2)
fig.savefig(ROOT / "docs" / "overview.png", dpi=150, facecolor="white")
