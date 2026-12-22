# scripts/plot_large.py
# Graphs for the 10M to 40M row runs. Run from the PGC_Course_Project folder:
#   python scripts\plot_large.py
import csv
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = {"synthetic": "Synthetic", "text": "Wikipedia text", "criteo": "Criteo ads"}
SERIES = [("cpu_ms", "CPU (1 thread)", "#257de0"), ("naive_ms", "CUDA naive", "#f47230"), ("warp_ms", "CUDA warp", "#00b894")]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#c2c2c2"})

data = {}
for name in NAMES:
    path = f"results/large_{name}.csv"
    if os.path.exists(path):
        with open(path) as f:
            data[name] = [r for r in csv.DictReader(f) if r["mode"] == "sum"]   # mean is within about 1% on the GPU
if not data:
    raise SystemExit("No results/large_*.csv found. Run scripts\\run_large.ps1 first.")


def label(r):
    return f"{int(r['V']) // 10**6}M × {r['D']}\n{float(r['table_gb']):.2f} GB"


def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


os.makedirs("results/plots", exist_ok=True)

# Graph 1: time per table size, one panel per dataset, shared log axis
fig, axes = plt.subplots(1, len(data), figsize=(6.4 * len(data) + 0.6, 5), sharey=True, squeeze=False)
for ax, (name, rows) in zip(axes[0], data.items()):
    for k, (col, lab, color) in enumerate(SERIES):
        vals = [float(r[col]) for r in rows]
        bars = ax.bar([i + (k - 1) * 0.27 for i in range(len(rows))], vals, 0.25, color=color, label=lab)
        ax.bar_label(bars, [f"{v:.1f}" if v >= 10 else f"{v:.2f}" for v in vals], fontsize=7.5, color=INK, padding=2)
    ax.set_yscale("log")
    ax.set_xticks(range(len(rows)), [label(r) for r in rows], fontsize=9)
    ax.set_title(NAMES[name], fontsize=11, loc="left")
    style(ax)
axes[0][0].set_ylabel("Median time (ms, log scale)")
fig.suptitle("Time for 20,000 bags on 10M to 40M row tables (sum)", fontsize=13, x=0.01, ha="left")
h, lab = axes[0][0].get_legend_handles_labels()
fig.legend(h, lab, loc="upper left", bbox_to_anchor=(0.005, 0.945), ncol=3, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig("results/plots/large_time.png", dpi=150)

# Graph 2: warp speedup over naive (one measure, one panel per dataset)
fig, axes = plt.subplots(1, len(data), figsize=(5 * len(data) + 0.6, 3.8), sharey=True, squeeze=False)
for ax, (name, rows) in zip(axes[0], data.items()):
    vals = [float(r["speedup_warp_vs_naive"]) for r in rows]
    bars = ax.bar(range(len(rows)), vals, 0.4, color="#00b894")
    ax.bar_label(bars, [f"{v:.1f}x" for v in vals], fontsize=9, color=INK, padding=2)
    ax.set_xticks(range(len(rows)), [label(r) for r in rows], fontsize=8.5)
    ax.set_title(NAMES[name], fontsize=11, loc="left")
    style(ax)
axes[0][0].set_ylabel("Speedup (naive time / warp time)")
fig.suptitle("Warp kernel speedup over the naive kernel (sum)", fontsize=13, x=0.01, ha="left")
fig.tight_layout()
fig.savefig("results/plots/large_speedup.png", dpi=150)
print("Saved results/plots/large_time.png and large_speedup.png for:", ", ".join(data))
