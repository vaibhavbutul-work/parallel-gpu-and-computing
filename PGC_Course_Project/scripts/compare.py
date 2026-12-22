# scripts/compare.py
# Compares CPU, naive CUDA and warp CUDA on five parameters and draws slide-ready graphs:
#   1 execution time   2 speedup   3 effect of irregular access   4 end-to-end time   5 scalability
#   python scripts\compare.py            (measure, save results/compare.csv, draw graphs)
#   python scripts\compare.py --plot     (only redraw the graphs from the saved CSV)
# The dashboard's "Run comparison" button uses plan() and summarise() from this file.
import csv
import json
import os
import statistics as st
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "results", "compare.csv")
PLOTS = os.path.join(ROOT, "results", "plots")
WAYS = ("cpu", "naive", "warp")
MAIN_B = 20000                                    # bag count used for parameters 1 to 4
BAGS = (1, 10, 100, 1000, 5000, MAIN_B, 100000)   # parameter 5


def plan(dataset, rounds):
    """Ordered (source, bags) steps. Nearby and scattered alternate so slow drift affects both equally."""
    return [("near", MAIN_B), ("scattered", MAIN_B)] * rounds + [(dataset, b) for b in BAGS] * (1 if rounds < 5 else 3)


def wins_from(scale, key):
    """Smallest tested bag count from which this GPU time beats the CPU at every larger tested count."""
    best = None
    for r in reversed(scale):
        if r[key] >= r["cpu_ms"]:
            break
        best = r["B"]
    return best


def summarise(rows):
    """Turns the finished steps into the five parameters. Works with an unfinished list too."""
    out = {"pass": all(r["pass"] for r in rows), "steps": len(rows)}
    near = [r for r in rows if r["source"] == "near"]
    far = [r for r in rows if r["source"] == "scattered"]
    if near and far:
        med = {w: (st.median(r[w + "_ms"] for r in near), st.median(r[w + "_ms"] for r in far)) for w in WAYS}
        out["irregular"] = {w: {"near": a, "scattered": b, "ratio": b / a} for w, (a, b) in med.items()}
    scale = []                               # one row per bag count: the median over its rounds
    for b in BAGS:
        same = [r for r in rows if r["source"] not in ("near", "scattered") and r["B"] == b]
        if same:
            scale.append({k: st.median(r[k] for r in same) if k.endswith(("_ms", "_in", "_calc", "_out", "_e2e")) else v
                          for k, v in same[0].items()})
    if scale:
        out["scale"] = scale
    main = next((r for r in scale if r["B"] == MAIN_B), None)
    if main:
        out["main"] = main
        # The CPU has nothing to copy, so its end-to-end time is its calculation time.
        out["e2e"] = {"cpu": {"in": 0, "calc": main["cpu_ms"], "out": 0, "total": main["cpu_ms"]},
                      **{w: {"in": main[w + "_in"], "calc": main[w + "_calc"], "out": main[w + "_out"],
                             "total": main[w + "_e2e"]} for w in ("naive", "warp")}}
    if len(scale) == len(BAGS):
        out["wins"] = {k: wins_from(scale, k) for k in ("naive_ms", "warp_ms", "naive_e2e", "warp_e2e")}
    return out


def measure(V=10_000_000, D=32, mode="mean", rounds=7, cpu_reps=15, gpu_reps=20):
    ds = "text" if os.path.exists(os.path.join(ROOT, "data", "text.bag")) else "synthetic"
    p = subprocess.Popen([os.path.join(ROOT, "embedding_bag.exe"), "--serve"], text=True, cwd=ROOT,
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         creationflags=getattr(subprocess, "HIGH_PRIORITY_CLASS", 0))

    def ask(cmd, last):
        p.stdin.write(cmd + "\n")
        p.stdin.flush()
        while True:
            line = p.stdout.readline()
            if not line:
                sys.exit("embedding_bag.exe stopped unexpectedly")
            ev = json.loads(line)
            if ev["ev"] == "error":
                sys.exit("Error: " + ev["msg"])
            if ev["ev"] == last:
                return ev

    if ds == "text":
        ask("data text data/text.bag", "data")
    ask(f"load {V} {D}", "loaded")
    rows = []
    print(f"{'bags from':<11}{'bags':>7}{'CPU ms':>10}{'naive ms':>10}{'warp ms':>10}{'naive e2e':>11}{'warp e2e':>10}")
    for source, B in plan(ds, rounds):
        r = ask(f"measure {mode} {source} {B} 200 {cpu_reps} {gpu_reps}", "measure")
        r.pop("ev")
        rows.append({"V": V, "D": D, "mode": mode, **r})
        print(f"{source:<11}{B:>7}{r['cpu_ms']:>10.4f}{r['naive_ms']:>10.4f}{r['warp_ms']:>10.4f}"
              f"{r['naive_e2e']:>11.4f}{r['warp_e2e']:>10.4f}  {'PASS' if r['pass'] else 'FAIL'}", flush=True)
    p.stdin.write("quit\n")
    p.stdin.flush()
    with open(CSV, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    return rows


def load():
    with open(CSV) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k == "pass":
                r[k] = v == "True"
            elif k not in ("source", "mode"):
                r[k] = float(v)
        r["B"], r["V"], r["D"] = int(r["B"]), int(r["V"]), int(r["D"])
    return rows


# ---------------- Graphs (16:9, large text, white background, for slides) ----------------
NAME = {"cpu": "CPU (1 thread)", "naive": "CUDA naive", "warp": "CUDA warp"}
COLOR = {"cpu": "#257de0", "naive": "#f47230", "warp": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
COPY_IN, COPY_OUT = "#8a8a8a", "#c4c4c4"


def ms(v):
    return f"{v:.0f}" if v >= 100 else f"{v:.1f}" if v >= 10 else f"{v:.2f}" if v >= 0.995 else f"{v:.3f}"


def times(v):
    return f"{v:.0f}x" if v >= 100 else f"{v:.1f}x" if v >= 10 else f"{v:.2f}x"


def clean(ax, grid):
    ax.spines[["top", "right", "left" if grid == "y" else "bottom"]].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis=grid, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def hbars(ax, vals, fmt, xlabel):
    ax.barh(range(len(vals)), list(vals.values()), 0.5, color=[COLOR[w] for w in vals])
    for i, v in enumerate(vals.values()):
        ax.annotate(fmt(v), (v, i), xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontweight="bold",
                    zorder=5, bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
    ax.set_yticks(range(len(vals)), [NAME[w] for w in vals], color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals.values()) * 1.18)
    ax.set_xlabel(xlabel)
    clean(ax, "x")


def g_time(ax, s):
    hbars(ax, {w: s["main"][w + "_ms"] for w in WAYS}, lambda v: ms(v) + " ms", "Calculation time (ms), lower is better")


def g_speed(ax, s):
    m = s["main"]
    hbars(ax, {w: m["cpu_ms"] / m[w + "_ms"] for w in WAYS}, times, "Times faster than the CPU, higher is better")


def g_irregular(ax, s):
    hbars(ax, {w: s["irregular"][w]["ratio"] for w in WAYS}, times, "Scattered time / nearby time (1x = no slowdown)")
    ax.axvline(1, color=INK2, linestyle=(0, (6, 4)), linewidth=1.5)


def g_e2e(ax, s):
    for i, w in enumerate(WAYS):
        e, left = s["e2e"][w], 0
        for k, c in (("in", COPY_IN), ("calc", COLOR[w]), ("out", COPY_OUT)):
            ax.barh(i, e[k], 0.5, left=left, color=c, edgecolor="white", linewidth=0.6 if w != "cpu" else 0)
            left += e[k]
        ax.annotate(ms(e["total"]) + " ms", (left, i), xytext=(6, 0), textcoords="offset points", va="center",
                    color=INK, fontweight="bold")
    ax.set_yticks(range(3), [NAME[w] for w in WAYS], color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, max(s["e2e"][w]["total"] for w in WAYS) * 1.18)
    ax.set_xlabel("End-to-end time (ms), lower is better")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=COPY_IN, label="Copy bags to GPU"), Patch(color=COPY_OUT, label="Copy result back"),
                       ], frameon=False, loc="lower right", title="Coloured part: calculation", alignment="left")
    clean(ax, "x")


def g_scale(ax, s):
    ends = []
    for w in WAYS:
        y = [r[w + "_ms"] for r in s["scale"]]
        ax.plot([r["B"] for r in s["scale"]], y, color=COLOR[w], linewidth=2.5, marker="o", markersize=8,
                markeredgecolor="white", markeredgewidth=1.5, label=NAME[w])
        ends.append((y[-1], w))
    for y, w in ends:
        ax.annotate(NAME[w], (s["scale"][-1]["B"], y), xytext=(10, 0), textcoords="offset points", va="center", color=INK)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.7, 1.2e6)
    ax.set_xticks([1, 10, 100, 1000, 10000, 100000], ["1", "10", "100", "1,000", "10K", "100K"])
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
    ax.minorticks_off()
    ax.set_xlabel("Number of bags (log scale)")
    ax.set_ylabel("Calculation time (ms, log scale)")
    clean(ax, "y")


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = summarise(rows)
    m, irr, e, win = s["main"], s["irregular"], s["e2e"], s["wins"]
    src = {"text": "Wikipedia text", "synthetic": "synthetic bags"}[m["source"]]
    setup = f"{m['V'] // 10**6}M x {m['D']} table, {MAIN_B:,} bags, {src}, {m['mode']}"

    def won(k):
        return f"from {win[k]:,} bags" if win[k] else "at no tested size"

    G = [("time", g_time, "1. Execution time", f"Warp finishes in {ms(m['warp_ms'])} ms", setup + ". GPU: calculation only."),
         ("speedup", g_speed, "2. Speedup", f"Warp is {times(m['naive_ms'] / m['warp_ms'])} faster than naive",
          setup + ". GPU: calculation only."),
         ("irregular", g_irregular, "3. Effect of irregular access",
          f"Scattering the rows slows the versions by at most {max(0, max(v['ratio'] for v in irr.values()) - 1):.0%}",
          f"{m['V'] // 10**6}M x {m['D']} table, {MAIN_B:,} bags of 32 rows. Nearby: rows of a bag within 256 rows."),
         ("end_to_end", g_e2e, "4. End-to-end time",
          f"With copying, warp is {times(e['naive']['total'] / e['warp']['total'])} faster than naive and "
          f"{times(e['cpu']['total'] / e['warp']['total'])} faster than the CPU",
          setup + ". The table is already on the GPU."),
         ("scalability", g_scale, "5. Scalability", f"Warp beats the CPU {won('warp_ms')} (with copying: {won('warp_e2e')})",
          f"{m['V'] // 10**6}M x {m['D']} table, {src}, {m['mode']}. GPU: calculation only.")]
    base = {"font.family": ["Segoe UI", "DejaVu Sans"], "text.color": INK, "axes.labelcolor": INK2,
            "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#c2c2c2"}
    os.makedirs(PLOTS, exist_ok=True)
    with plt.rc_context({**base, "font.size": 15}):
        for i, (name, fn, head, claim, note) in enumerate(G, 1):
            fig, ax = plt.subplots(figsize=(12.8, 7.2))
            fn(ax, s)
            fig.text(0.03, 0.93, f"{head}: CPU vs naive vs warp", fontsize=24, fontweight="bold")
            fig.text(0.03, 0.875, claim, fontsize=17, color=INK2)
            fig.text(0.03, 0.025, note, fontsize=12, color=INK2)
            fig.tight_layout(rect=(0.02, 0.06, 0.98, 0.85))
            fig.savefig(os.path.join(PLOTS, f"compare_{i}_{name}.png"), dpi=150)
            plt.close(fig)
    with plt.rc_context({**base, "font.size": 10.5}):
        fig, axes = plt.subplots(2, 3, figsize=(16, 9))
        for ax, (_, fn, head, _, _) in zip(axes.flat, G):
            fn(ax, s)
            ax.set_title(head, loc="left", fontsize=14, fontweight="bold", pad=10)
        ax = axes.flat[5]
        ax.axis("off")
        cell = [[ms(m[w + "_ms"]) for w in WAYS], ["1x"] + [times(m["cpu_ms"] / m[w + "_ms"]) for w in WAYS[1:]],
                [times(irr[w]["ratio"]) for w in WAYS], [ms(e[w]["total"]) for w in WAYS],
                [ms(s["scale"][0][w + "_ms"]) for w in WAYS], [ms(s["scale"][-1][w + "_ms"]) for w in WAYS]]
        t = ax.table(cell, rowLabels=["1. Time (ms)", "2. Speedup vs CPU", "3. Scattered / nearby", "4. End-to-end (ms)",
                                      "5. Time, 1 bag (ms)", "5. Time, 100K bags (ms)"],
                     colLabels=["CPU", "Naive", "Warp"], cellLoc="center", bbox=(0.42, 0.05, 0.58, 0.9))
        t.auto_set_font_size(False)
        t.set_fontsize(11.5)
        for c in t.get_celld().values():
            c.set_edgecolor(GRID)
        ax.set_title("All results", loc="left", fontsize=14, fontweight="bold", pad=10)
        fig.suptitle("CPU vs naive CUDA vs warp CUDA on five parameters", x=0.02, ha="left", fontsize=20, fontweight="bold")
        fig.text(0.02, 0.012, setup + ". Parameter 3 uses generated nearby and scattered rows.", color=INK2)
        fig.tight_layout(rect=(0.01, 0.03, 0.99, 0.96), h_pad=2.5, w_pad=2)
        fig.savefig(os.path.join(PLOTS, "compare_all.png"), dpi=150)
        plt.close(fig)
    print(f"\n{'Parameter':<40}{'CPU':>10}{'naive':>10}{'warp':>10}")
    for name, f in (("1. Execution time (ms)", lambda w: ms(m[w + "_ms"])),
                    ("2. Speedup vs CPU", lambda w: times(m["cpu_ms"] / m[w + "_ms"])),
                    ("3. Irregular access (scattered/nearby)", lambda w: times(irr[w]["ratio"])),
                    ("4. End-to-end time (ms)", lambda w: ms(e[w]["total"])),
                    ("5. Scalability: time for 1 bag (ms)", lambda w: f"{s['scale'][0][w + '_ms']:.4f}"),
                    ("5. Scalability: time for 100K bags (ms)", lambda w: ms(s["scale"][-1][w + "_ms"]))):
        print(f"{name:<40}" + "".join(f"{f(w):>10}" for w in WAYS))
    print(f"Warp beats the CPU {won('warp_ms')} (with copying: {won('warp_e2e')}). "
          f"All {len(rows)} steps: {'PASS' if s['pass'] else 'FAIL'}")
    print("Saved results/plots/compare_*.png")


if __name__ == "__main__":
    plot(load() if "--plot" in sys.argv else measure())
