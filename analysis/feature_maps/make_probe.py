"""Linear-probe comparison across runs (reads linear_probe.json of each run). Add new runs (e.g. dn_full) to RUNS."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

UP = "/mnt/user-data/uploads/dl_proj"
R = f"{UP}/results_region_ablation_e20_s0/runs"
# name -> (path to linear_probe.json, pretrain epochs)
RUNS = {
    "PCD": (f"{R}/pcd_e20_s0/linear_probe.json", 20),
    "PCD-region": (f"{R}/pcd_region_e20_s0/linear_probe.json", 20),
    "PCD-region k=1": (f"{R}/pcd_region_k1_e20_s0/linear_probe.json", 20),
    "PCD-xattn": (f"{R}/pcd_xattn_e30_s0/linear_probe.json", 30),
    # "PCD-DN full": (f"{R}/dn_full_e20_s0/linear_probe.json", 20),   # <- add DN runs here once trained
}

rows = []
for name, (path, ep) in RUNS.items():
    j = json.load(open(path))
    last = j["log"][-1]
    rows.append(dict(name=name, ep=ep, final=j["final_top1"], best=j["best_top1"], top5=last["top5"],
                     curve=[(l["epoch"], l["top1"]) for l in j["log"]]))

with open("linear_probe_table.md", "w") as f:
    f.write("| Variant | Pretrain epochs | Final top-1 | Best top-1 | Final top-5 |\n|---|---|---|---|---|\n")
    for r in rows:
        f.write(f"| {r['name']} | {r['ep']} | {r['final']:.2f} | {r['best']:.2f} | {r['top5']:.2f} |\n")
with open("linear_probe_table.csv", "w") as f:
    f.write("variant,pretrain_epochs,final_top1,best_top1,final_top5\n")
    for r in rows:
        f.write(f"{r['name']},{r['ep']},{r['final']:.2f},{r['best']:.2f},{r['top5']:.2f}\n")
print(open("linear_probe_table.md").read())

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1.1, 1]))
cols = ["#4c72b0", "#55a868", "#8172b2", "#c44e52"]
for i, r in enumerate(rows):
    hatch = "//" if r["ep"] != 20 else None
    b = ax[0].bar(i, r["final"], color=cols[i % 4], hatch=hatch, edgecolor="white" if hatch else None)
    ax[0].text(i, r["final"] + 0.4, f"{r['final']:.1f}", ha="center", fontsize=9)
ax[0].set_xticks(range(len(rows)))
ax[0].set_xticklabels([r["name"] + ("\n(30 ep)" if r["ep"] != 20 else "\n(20 ep)") for r in rows], fontsize=8)
ax[0].set_ylabel("ImageNet-100 linear-probe top-1 (%)")
lo = min(r["final"] for r in rows)
ax[0].set_ylim(lo - 8, max(r["final"] for r in rows) + 4)
ax[0].set_title("Final top-1 (hatched = not like-for-like, see note)", fontsize=9)
for i, r in enumerate(rows):
    xs, ys = zip(*r["curve"])
    ax[1].plot(xs, ys, marker="o", color=cols[i % 4], label=r["name"], ls="--" if r["ep"] != 20 else "-")
ax[1].set_xlabel("linear-probe epoch")
ax[1].set_ylabel("top-1 (%)")
ax[1].set_title("Probe training curves (cached center-crop features)", fontsize=9)
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig("fig_linear_probe.png", dpi=160)
