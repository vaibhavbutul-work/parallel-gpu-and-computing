import csv
import matplotlib.pyplot as plt

# Read results and retain the latest result for each mode and batch size
latest = {}

with open("results.csv", "r", newline="") as f:
    for row in csv.DictReader(f):
        key = (row["mode"], int(row["batch_size"]))
        latest[key] = row

batch_sizes = [32, 64, 128, 256]

fp32 = [latest[("FP32", b)] for b in batch_sizes]
amp = [latest[("AMP", b)] for b in batch_sizes]

print("\nFINAL COMPARISON")
print("-" * 90)
print(f"{'Batch':<10}{'FP32 Time':<15}{'AMP Time':<15}{'FP32 Acc':<15}{'AMP Acc':<15}")
print("-" * 90)

for i, b in enumerate(batch_sizes):
    print(
        f"{b:<10}"
        f"{fp32[i]['avg_epoch_s']:<15}"
        f"{amp[i]['avg_epoch_s']:<15}"
        f"{fp32[i]['final_acc']:<15}"
        f"{amp[i]['final_acc']:<15}"
    )

# Save clean comparison CSV
with open("comparison.csv", "w", newline="") as f:
    fields = ["batch_size", "fp32_time", "amp_time",
              "fp32_accuracy", "amp_accuracy",
              "fp32_memory", "amp_memory"]
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for i, b in enumerate(batch_sizes):
        writer.writerow({
            "batch_size": b,
            "fp32_time": fp32[i]["avg_epoch_s"],
            "amp_time": amp[i]["avg_epoch_s"],
            "fp32_accuracy": fp32[i]["final_acc"],
            "amp_accuracy": amp[i]["final_acc"],
            "fp32_memory": fp32[i]["peak_mem_mb"],
            "amp_memory": amp[i]["peak_mem_mb"]
        })

# Generate comparison graph
metrics = [
    ("avg_epoch_s", "Average Epoch Time (seconds)"),
    ("final_acc", "Final Test Accuracy (%)"),
    ("peak_mem_mb", "Peak GPU Memory (MB)")
]

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
x = range(len(batch_sizes))
width = 0.35

for ax, (metric, title) in zip(axes, metrics):
    fp_values = [float(r[metric]) for r in fp32]
    amp_values = [float(r[metric]) for r in amp]

    ax.bar([v - width/2 for v in x], fp_values, width, label="FP32")
    ax.bar([v + width/2 for v in x], amp_values, width, label="AMP")
    ax.set_title(title)
    ax.set_xlabel("Batch Size")
    ax.set_xticks(list(x))
    ax.set_xticklabels(batch_sizes)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("comparison.png", dpi=300)
print("\nCreated comparison.csv and comparison.png")
