"""Rebuild the paired FRD plot for setting B from the published intervals."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

base = Path(__file__).resolve().parent
with (base / "intervals.csv").open(newline="") as source:
    rows = {
        row["balanced_minus"]: row
        for row in csv.DictReader(source)
        if row["metric"] == "exact_FRD"
    }

comparators = {
    "B-nearest": "Nearest target",
    "B-chamfer": "Bidirectional Chamfer",
    "B-hard_hungarian": "Hungarian",
}
plt.rcParams.update({
    "font.family": "serif", "font.size": 10, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
})
fig, ax = plt.subplots(figsize=(5.5, 2.05), layout="constrained")
ax.axvline(0, ls="--", c="#7f8a93", lw=1, zorder=0)
for y, key in enumerate(comparators):
    x, lo, hi = (float(rows[key][k]) for k in ("delta", "ci_low", "ci_high"))
    ax.errorbar(x, y, xerr=[[x - lo], [hi - x]], color="#1d5982", fmt="o",
                capsize=4, lw=1.7, markersize=5)
ax.set_yticks(range(3), list(comparators.values()))
ax.set_ylim(2.5, -0.5)
ax.tick_params(axis="y", length=0, pad=8)
ax.set_xlabel("FRD difference (balanced OT minus comparator)")
ax.margins(x=.08)
fig.savefig(base / "figure4.pdf")
plt.close(fig)
