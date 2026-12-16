# scripts/plot_results.py
# Run from the PGC_Course_Project folder:  python scripts\plot_results.py
import csv
import os
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("results/results.csv")))
os.makedirs("results/plots", exist_ok=True)

labels = [f"{r['tag']}\n{r['pattern']}/{r['lens']}/{r['mode']}" for r in rows]
cpu   = [float(r["cpu_ms"]) for r in rows]
naive = [float(r["naive_ms"]) for r in rows]
warp  = [float(r["warp_ms"]) for r in rows]
speed = [float(r["speedup_warp_vs_naive"]) for r in rows]

x = list(range(len(rows)))
w = 0.27

# Graph 1: execution time of each version (log scale)
fig, ax = plt.subplots(figsize=(max(10, len(rows) * 0.8), 6))
ax.bar([i - w for i in x], cpu,   w, label="CPU reference")
ax.bar(x,                  naive, w, label="CUDA naive (thread per bag)")
ax.bar([i + w for i in x], warp,  w, label="CUDA warp (warp per bag)")
ax.set_yscale("log")
ax.set_ylabel("Median time (ms, log scale)")
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=90, fontsize=7)
ax.set_title("Embedding-Bag execution time: CPU vs CUDA versions")
ax.legend()
fig.tight_layout()
fig.savefig("results/plots/time_comparison.png", dpi=150)

# Graph 2: speedup of warp version over naive version
fig2, ax2 = plt.subplots(figsize=(max(10, len(rows) * 0.8), 5))
ax2.bar(x, speed)
ax2.axhline(1.0, color="red", linestyle="--", label="no speedup (1.0x)")
ax2.set_ylabel("Speedup (naive time / warp time)")
ax2.set_xticks(x)
ax2.set_xticklabels(labels, rotation=90, fontsize=7)
ax2.set_title("Speedup of warp-per-bag kernel over naive CUDA kernel")
ax2.legend()
fig2.tight_layout()
fig2.savefig("results/plots/speedup.png", dpi=150)

print("Saved results/plots/time_comparison.png and results/plots/speedup.png")