"""
Experiment 8 - Mixed Precision Model Training
Graph generator.

Reads  : ../results/results.csv     (written by lab_common.save_result during the lab)
         ../results/epoch_log.csv   (per-epoch lines typed from screenshots 08 and 09)
Writes : ../graphs/*.png
         ../results/summary_metrics.csv

Usage  : python scripts/generate_graphs.py   (run from the Experiment_8 folder)
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "graphs")
os.makedirs(OUT, exist_ok=True)

C32, C16, GREY = "#2563EB", "#F59E0B", "#6B7280"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

raw = pd.read_csv(os.path.join(RES, "results.csv"))
# Like compare.py: if a (mode, batch) pair was run twice, the latest row is used.
res = raw.drop_duplicates(subset=["mode", "batch_size"], keep="last").set_index(["mode", "batch_size"])
ep = pd.read_csv(os.path.join(RES, "epoch_log.csv"))
BS = [32, 64, 128, 256]


def v(mode, bs, col):
    return float(res.loc[(mode, bs), col])


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- summary --
rows = []
for bs in BS:
    t32, t16 = v("FP32", bs, "avg_epoch_s"), v("AMP", bs, "avg_epoch_s")
    m32, m16 = v("FP32", bs, "peak_mem_mb"), v("AMP", bs, "peak_mem_mb")
    a32, a16 = v("FP32", bs, "final_acc"), v("AMP", bs, "final_acc")
    b32 = ep[(ep["mode"] == "FP32") & (ep.batch_size == bs)].test_acc_pct.max()
    b16 = ep[(ep["mode"] == "AMP") & (ep.batch_size == bs)].test_acc_pct.max()
    rows += [
        [bs, "AMP speed-up (FP32 epoch time / AMP epoch time)", round(t32 / t16, 2), "x"],
        [bs, "AMP memory saving (1 - AMP / FP32 peak memory)", round(100 * (1 - m16 / m32)), "%"],
        [bs, "Final accuracy difference (AMP - FP32)", round(a16 - a32, 2), "points"],
        [bs, "Best epoch accuracy FP32", b32, "%"],
        [bs, "Best epoch accuracy AMP", b16, "%"],
        [bs, "Total time for 5 epochs FP32", v("FP32", bs, "total_s"), "s"],
        [bs, "Total time for 5 epochs AMP", v("AMP", bs, "total_s"), "s"],
    ]
first = raw.iloc[0]
rows.append(["128 (first single run)", "Earlier FP32 run at batch 128 (avg epoch s / peak MB / final acc)",
             f"{first.avg_epoch_s} / {first.peak_mem_mb} / {first.final_acc}", ""])
summary = pd.DataFrame(rows, columns=["Batch_size", "Metric", "Value", "Unit"])
summary.to_csv(os.path.join(RES, "summary_metrics.csv"), index=False)

x = list(range(len(BS)))
w = 0.38

# ------------------------------------------------------ 01 time per epoch --
fig, ax = plt.subplots(figsize=(9.5, 4.8))
t32 = [v("FP32", b, "avg_epoch_s") for b in BS]
t16 = [v("AMP", b, "avg_epoch_s") for b in BS]
b1 = ax.bar([i - w / 2 for i in x], t32, w, color=C32, label="FP32")
b2 = ax.bar([i + w / 2 for i in x], t16, w, color=C16, label="AMP (mixed precision)")
for bar, val in list(zip(b1, t32)) + list(zip(b2, t16)):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.3, f"{val:.2f}", ha="center", fontsize=10)
for i, b in enumerate(BS):
    ax.text(i, max(t32[i], t16[i]) + 2.0, f"{t32[i] / t16[i]:.2f}x", ha="center", fontsize=10.5,
            weight="bold", color="#16A34A" if t32[i] > t16[i] else "#DC2626")
ax.set_xticks(x)
ax.set_xticklabels(BS)
ax.set_xlabel("Batch size")
ax.set_ylabel("Average time per epoch (s), epochs 2-5")
ax.set_ylim(0, max(t32) * 1.25)
ax.legend(frameon=False, loc="upper left")
ax.set_title("Time per epoch on MNIST (bold = AMP speed-up over FP32)")
save(fig, "01_time_per_epoch_fp32_vs_amp.png")

# ------------------------------------------------------- 02 AMP speed-up --
fig, ax = plt.subplots(figsize=(8, 4.2))
sp = [a / b for a, b in zip(t32, t16)]
bars = ax.bar([str(b) for b in BS], sp, color=["#DC2626" if s < 1 else "#16A34A" for s in sp], width=0.55)
ax.axhline(1.0, ls="--", color=GREY)
ax.text(0.5, 0.97, "1.0x =\nno gain", ha="center", va="top", color=GREY, fontsize=10)
for bar, s in zip(bars, sp):
    ax.text(bar.get_x() + bar.get_width() / 2, s + 0.02, f"{s:.2f}x", ha="center", weight="bold")
ax.set_xlabel("Batch size")
ax.set_ylabel("Speed-up (FP32 time / AMP time)")
ax.set_ylim(0, 1.5)
ax.set_title("AMP gain grows with batch size: none at 32, about 1.3x at 128-256")
save(fig, "02_amp_speedup_by_batch_size.png")

# ------------------------------------------------------- 03 peak memory --
fig, ax = plt.subplots(figsize=(9.5, 4.8))
m32 = [v("FP32", b, "peak_mem_mb") for b in BS]
m16 = [v("AMP", b, "peak_mem_mb") for b in BS]
b1 = ax.bar([i - w / 2 for i in x], m32, w, color=C32)
b2 = ax.bar([i + w / 2 for i in x], m16, w, color=C16)
for bar in (b1[0], b2[0]):                    # first run of each Python process
    bar.set_hatch("//")
    bar.set_alpha(0.55)
for bar, val in list(zip(b1, m32)) + list(zip(b2, m16)):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 30, f"{val:.0f}", ha="center", fontsize=10)
ax.set_xticks(x)
ax.set_xticklabels(BS)
ax.set_xlabel("Batch size")
ax.set_ylabel("Peak GPU memory allocated (MB)")
ax.set_ylim(0, max(m32) * 1.15)
ax.legend(handles=[Patch(color=C32, label="FP32"), Patch(color=C16, label="AMP"),
                   Patch(facecolor="white", edgecolor="black", hatch="//",
                         label="first run in its Python process (includes one-time start-up memory)")],
          frameon=False, loc="upper right", fontsize=9.5)
ax.set_title("Peak GPU memory: AMP uses 43-61 % less at batch 64-256")
save(fig, "03_peak_gpu_memory.png")

# --------------------------------------------- 04 test accuracy per epoch --
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
shades = {32: "#93C5FD", 64: "#3B82F6", 128: "#1D4ED8", 256: "#1E3A8A"}
shades16 = {32: "#FCD34D", 64: "#F59E0B", 128: "#D97706", 256: "#92400E"}
for ax, mode, pal in [(axes[0], "FP32", shades), (axes[1], "AMP", shades16)]:
    for b in BS:
        d = ep[(ep["mode"] == mode) & (ep.batch_size == b)]
        ax.plot(d.epoch, d.test_acc_pct, marker="o", color=pal[b], lw=2, label=f"batch {b}")
    ax.set_title(f"{mode}: test accuracy after each epoch")
    ax.set_xlabel("Epoch")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.legend(frameon=False, fontsize=9.5, loc="lower right")
axes[0].set_ylabel("Test accuracy (%)")
axes[0].set_ylim(85, 100)
save(fig, "04_test_accuracy_per_epoch.png")

print("Graphs written to", OUT)
print(summary.to_string(index=False))
