"""Linear-probe comparison of the PCD variants (reads linear_probe.json of every run).
usage: python3 -I probe_fig.py
"""
import csv
import json
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

UP = "/mnt/user-data/uploads/dl_proj"
R = f"{UP}/results_region_ablation_e20_s0/runs"
# (label, path, pretrain epochs, iters/epoch, GPUs inferred from the logs)
RUNS = [
    ("PCD", f"{R}/pcd_e20_s0/linear_probe.json", 20, 164, 3),
    ("PCD-region", f"{R}/pcd_region_e20_s0/linear_probe.json", 20, 164, 3),
    ("PCD-region k=1", f"{R}/pcd_region_k1_e20_s0/linear_probe.json", 20, 164, 3),
    ("PCD-xattn", f"{R}/pcd_xattn_e30_s0/linear_probe.json", 30, 494, 1),
]
NVAL = 5000
rows = []
for name, path, ep, ipe, gpus in RUNS:
    d = json.load(open(path))
    last = d["log"][-1]
    p = last["top1"] / 100
    ci = 1.96 * math.sqrt(p * (1 - p) / NVAL) * 100  # binomial 95% CI on a 5000-image val set
    rows.append(dict(name=name, epochs=ep, steps=ep * ipe, gpus=gpus, top1=d["final_top1"], best=d["best_top1"],
                     top5=last["top5"], ci=ci, curve=[(l["epoch"], l["top1"]) for l in d["log"]]))

with open("probe_results.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["variant", "pretrain_epochs", "pretrain_steps", "gpus", "probe_top1_final", "probe_top1_best", "probe_top5_final", "top1_95ci_pm"])
    for r in rows:
        w.writerow([r["name"], r["epochs"], r["steps"], r["gpus"], f"{r['top1']:.2f}", f"{r['best']:.2f}", f"{r['top5']:.2f}", f"{r['ci']:.2f}"])

col = ["#3b6ea5", "#5aa469", "#d98e3a", "#9b9b9b"]
fig = plt.figure(figsize=(12, 7.2))
gs = fig.add_gridspec(2, 2, height_ratios=[2.2, 1], hspace=0.38, wspace=0.22)

ax = fig.add_subplot(gs[0, 0])
x = range(len(rows))
bars = ax.bar(x, [r["top1"] for r in rows], yerr=[r["ci"] for r in rows], capsize=4, color=col,
              edgecolor="black", linewidth=0.8)
bars[3].set_hatch("//")
for i, r in enumerate(rows):
    ax.text(i, r["top1"] + r["ci"] + 0.6, f"{r['top1']:.1f}", ha="center", fontsize=10, fontweight="bold")
ax.set_xticks(list(x))
ax.set_xticklabels([r["name"] for r in rows], fontsize=9)
ax.set_ylim(55, 82)
ax.set_ylabel("ImageNet-100 linear-probe top-1 (%)")
ax.set_title("Final linear-probe top-1 (cached centre-crop proxy)\nerror bars: 95% binomial CI, 5,000 val images", fontsize=10)
ax.text(3, 59, "NOT like-for-like:\n30 ep, 1 GPU,\n4.5x more steps", ha="center", fontsize=8, color="black",
        bbox=dict(boxstyle="round", fc="white", ec="gray"))
ax.grid(axis="y", alpha=0.3)

ax2 = fig.add_subplot(gs[0, 1])
for r, c in zip(rows, col):
    e, a = zip(*r["curve"])
    ax2.plot(e, a, marker="o", color=c, label=r["name"], linestyle="--" if r["name"] == "PCD-xattn" else "-")
ax2.set_xlabel("linear-probe epoch")
ax2.set_ylabel("val top-1 (%)")
ax2.set_title("Probe training curves", fontsize=10)
ax2.legend(fontsize=8)
ax2.grid(alpha=0.3)

ax3 = fig.add_subplot(gs[1, :])
ax3.axis("off")
cells = [[r["name"], f"{r['epochs']}", f"{r['steps']:,}", f"{r['gpus']}", f"{r['top1']:.2f}", f"{r['best']:.2f}", f"{r['top5']:.2f}",
          f"{r['top1'] - rows[0]['top1']:+.2f}"] for r in rows]
t = ax3.table(cellText=cells,
              colLabels=["variant", "pre-train\nepochs", "pre-train\nsteps", "GPUs\n(inferred)", "probe top-1\nfinal", "probe top-1\nbest", "probe top-5\nfinal", "top-1 vs\nPCD"],
              loc="center", cellLoc="center")
t.auto_set_font_size(False)
t.set_fontsize(9)
t.scale(1, 1.6)
for j in range(8):
    t[(4, j)].set_facecolor("#eeeeee")
fig.suptitle("PCD variants: linear-probe comparison (single seed)", fontsize=12)
fig.savefig("fig_linear_probe.png", dpi=160, bbox_inches="tight")
for r in rows:
    print(r["name"], r["top1"], r["best"], r["top5"], "+-%.2f" % r["ci"], r["steps"])
