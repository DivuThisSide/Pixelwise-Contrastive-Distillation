"""Layer-by-layer feature maps + linear-probe comparison, now including the PCD-DN (dn_full) run.
python3 -I make_figs_dn.py   (pure NumPy forward pass; needs numpy, Pillow, matplotlib)
"""
import json
import sys
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/claude/viz")  # reuse the NumPy ResNet-18 from make_figs.py
import make_figs as mf  # noqa: E402

UP = "/mnt/user-data/uploads/dl_proj"
DN = f"{UP}/dn_full_results-20261126T020525Z-1-001/dn_full_results"
RUNS = {
    "PCD (20ep)": (mf.RUNS["PCD (e20)"], f"{UP}/results_region_ablation_e20_s0/runs/pcd_e20_s0/linear_probe.json"),
    "PCD-region (20ep)": (mf.RUNS["PCD-region (e20)"], f"{UP}/results_region_ablation_e20_s0/runs/pcd_region_e20_s0/linear_probe.json"),
    "PCD-region k=1 (20ep)": (mf.RUNS["PCD-region k=1 (e20)"], f"{UP}/results_region_ablation_e20_s0/runs/pcd_region_k1_e20_s0/linear_probe.json"),
    "PCD-xattn (30ep)": (mf.RUNS["PCD-xattn (e30)"], f"{UP}/results_region_ablation_e20_s0/runs/pcd_xattn_e30_s0/linear_probe.json"),
    "PCD-DN full (50ep)": (f"{DN}/r18_backbone_d2.pkl", f"{DN}/linear_probe.json"),
}
# pre-training budget, read from each run's train_log.txt ("epoch: [E/E], iter: [i/N]") and args.txt
BUDGET = {  # epochs, iters/epoch, per-GPU batch (BS from args.txt; DN batch inferred = 126,689 / 989 ~ 128)
    "PCD (20ep)": (20, 164, 256), "PCD-region (20ep)": (20, 164, 256), "PCD-region k=1 (20ep)": (20, 164, 256),
    "PCD-xattn (30ep)": (30, 494, 256), "PCD-DN full (50ep)": (50, 989, 128),
}
# categorical slots 1-5 of the reference palette (validated: adjacent CVD dE >= 11.8, normal-vision dE >= 20.5)
COL = {"PCD (20ep)": "#257de0", "PCD-region (20ep)": "#f47230", "PCD-region k=1 (20ep)": "#00b894",
       "PCD-xattn (30ep)": "#f2a600", "PCD-DN full (50ep)": "#ee7fac"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": GRID, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})

IMGS = {"corn": "/home/claude/viz/paper_img1.png", "train": "/home/claude/viz/paper_img2.png",
        "pizza": "/home/claude/viz/paper_img3.png", "bus": "/home/claude/viz/bus.jpg"}


def probe_curve(path):
    j = json.load(open(path))
    return [(e["epoch"], e["top1"], e["top5"]) for e in j["log"]], j


def make_probe():
    names = list(RUNS)
    res = {}
    for n in names:
        log, j = probe_curve(RUNS[n][1])
        d = {e: (t1, t5) for e, t1, t5 in log}
        res[n] = dict(log=log, at50=d[50], final=(j["final_top1"], log[-1][2]), best=j["best_top1"], last_ep=log[-1][0])

    fig, (a, b) = plt.subplots(1, 2, figsize=(13.2, 5.4), gridspec_kw={"width_ratios": [1.05, 1]})
    fig.patch.set_facecolor("white")
    # ---- (a) bars: top-1 at probe epoch 50 (the only epoch every run has)
    ys = np.arange(len(names))[::-1]
    for y, n in zip(ys, names):
        v = res[n]["at50"][0]
        a.barh(y, v, height=0.52, color=COL[n], edgecolor="white", linewidth=2)
        ep, it, bs = BUDGET[n]
        a.text(v + 0.8, y + 0.07, f"{v:.1f}", va="center", fontsize=11, color=INK, fontweight="bold")
        a.text(v + 0.8, y - 0.2, f"{ep} ep x {it} it/ep (bs {bs}) = {ep * it:,} steps", va="center", fontsize=8, color=INK2)
    a.set_yticks(ys)
    a.set_yticklabels(names, fontsize=10, color=INK)
    a.set_xlim(0, 100)
    a.set_xlabel("ImageNet-100 linear-probe top-1 (%) at probe epoch 50")
    a.xaxis.grid(True, color=GRID, linewidth=0.8)
    a.set_axisbelow(True)
    for s in ("top", "right", "left"):
        a.spines[s].set_visible(False)
    a.tick_params(axis="y", length=0)
    a.set_title("Top-1 at probe epoch 50 (pre-training budgets differ)", fontsize=11, loc="left", color=INK)
    # ---- (b) probe curves
    for n in names:
        xs = [e for e, _, _ in res[n]["log"]]
        t1 = [t for _, t, _ in res[n]["log"]]
        b.plot(xs, t1, color=COL[n], linewidth=2, marker="o", markersize=6, markeredgecolor="white", markeredgewidth=1.5)
    # direct labels at line ends (nudged apart where values are close)
    ends = sorted([(res[n]["log"][-1][1], res[n]["log"][-1][0], n) for n in names])
    lab_y, last = {}, -1e9
    for v, x, n in ends:
        y = max(v, last + 1.5)
        lab_y[n], last = y, y
    for v, x, n in ends:
        b.text(x + 1.5, lab_y[n], n, color=INK, fontsize=8.5, va="center")
    b.axvline(50, color=GRID, linewidth=1, linestyle=(0, (4, 4)))
    b.text(50.8, 54.5, "probe epoch 50\n(bars at left)", fontsize=8, color=INK2, va="bottom")
    b.set_xlim(5, 128)
    b.set_ylim(54, 80)
    b.set_xlabel("linear-probe epoch")
    b.set_ylabel("top-1 (%)")
    b.yaxis.grid(True, color=GRID, linewidth=0.8)
    b.set_axisbelow(True)
    for s in ("top", "right"):
        b.spines[s].set_visible(False)
    b.set_title("Probe curves (DN probe ran to epoch 100)", fontsize=11, loc="left", color=INK)
    fig.suptitle("PCD variants: ImageNet-100 linear probe on the exported ResNet-18 backbone", fontsize=13, x=0.01, ha="left", color=INK)
    fig.text(0.01, 0.005, "Not a controlled comparison: the 20-epoch runs saw ~1/3 of the images per epoch (164 vs ~494-989 it/ep); DN used batch 128.",
             fontsize=8.5, color=INK2, ha="left")
    plt.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig("fig_linear_probe_with_dn.png", dpi=170)
    plt.close(fig)

    # table
    rows = ["| Variant | Pre-train | Steps | Probe top-1 @ep50 | Probe top-5 @ep50 | Final top-1 (last probe ep) | Best top-1 |",
            "|---|---|---|---|---|---|---|"]
    for n in names:
        ep, it, bs = BUDGET[n]
        r = res[n]
        rows.append(f"| {n} | {ep} ep, {it} it/ep, bs {bs} | {ep * it:,} | {r['at50'][0]:.2f} | {r['at50'][1]:.2f} | "
                    f"{r['final'][0]:.2f} (ep {r['last_ep']}) | {r['best']:.2f} |")
    open("linear_probe_table_with_dn.md", "w").write("\n".join(rows) + "\n")
    print("\n".join(rows))


def collect_maps(models):
    out = {}
    for iname, ipath in IMGS.items():
        x = mf.prep(ipath)
        for mname, p in models.items():
            f = mf.forward(p, x)
            out[(iname, mname)] = {k: f[k] for k in ("layer1", "layer2", "layer3", "layer4")}
        print("done", iname, flush=True)
    return out


def layer_figs(maps, names):
    cmap = plt.get_cmap("YlGnBu_r")
    for iname in IMGS:
        nr, nc = len(names), 5
        fig, ax = plt.subplots(nr, nc, figsize=(2.0 * nc, 2.0 * nr + 0.6))
        for r, m in enumerate(names):
            ax[r, 0].imshow(Image.open(IMGS[iname]).convert("RGB").resize((224, 224)))
            for c, L in enumerate(("layer1", "layer2", "layer3", "layer4")):
                h = mf.heat(maps[(iname, m)][L])
                ax[r, c + 1].imshow(cmap(mf.up(h, 224))[..., :3])
            for c in range(nc):
                ax[r, c].axis("off")
                if r == 0:
                    ax[r, c].set_title(["input", "layer1 (112x112)", "layer2 (56x56)", "layer3 (28x28)", "layer4 (14x14)"][c], fontsize=8)
            ax[r, 0].text(-0.04, 0.5, m, transform=ax[r, 0].transAxes, rotation=90, ha="right", va="center", fontsize=8)
        fig.suptitle(f"'{iname}': channel-mean activation after each ResNet stage (448x448 input; light = high)", fontsize=10)
        plt.tight_layout()
        fig.savefig(f"fig_layers_{iname}_with_dn.png", dpi=130)
        plt.close(fig)


def layer4_figs(maps, names):
    cmap = plt.get_cmap("YlGnBu_r")
    paper = Image.open("/mnt/user-data/uploads/f324b620-image.png").convert("RGB")
    pc = {"corn": 154, "train": 276, "pizza": 398}
    rows = ["corn", "train", "pizza"]
    ncol = 3 + len(names)
    fig, ax = plt.subplots(3, ncol, figsize=(2.05 * ncol, 2.05 * 3 + 0.7))
    heads = ["input", "paper: PCD", "paper: vectorized"] + [f"ours: {n}" for n in names]
    for r, i in enumerate(rows):
        y0 = pc[i]
        panels = [Image.open(IMGS[i]).convert("RGB").resize((244, 244)),
                  paper.crop((162, y0, 285, y0 + 122)).resize((244, 244)), paper.crop((286, y0, 408, y0 + 122)).resize((244, 244))]
        for c, p in enumerate(panels):
            ax[r, c].imshow(p)
        for j, n in enumerate(names):
            ax[r, 3 + j].imshow(cmap(mf.up(mf.heat(maps[(i, n)]["layer4"])))[..., :3])
        for c in range(ncol):
            ax[r, c].axis("off")
            if r == 0:
                ax[r, c].set_title(heads[c], fontsize=7.5)
    fig.suptitle("layer4 channel-mean feature maps incl. PCD-DN (448x448 input -> 14x14), light = high activation", fontsize=10)
    plt.tight_layout()
    fig.savefig("fig_layer4_heatmaps_with_dn.png", dpi=150)
    plt.close(fig)

    rows = list(IMGS)
    ncol = 1 + len(names)
    fig, ax = plt.subplots(len(rows), ncol, figsize=(2.1 * ncol, 2.1 * len(rows) + 0.7))
    for r, i in enumerate(rows):
        ax[r, 0].imshow(Image.open(IMGS[i]).convert("RGB").resize((244, 244)))
        for j, n in enumerate(names):
            ax[r, 1 + j].imshow(mf.up(mf.pca_rgb(maps[(i, n)]["layer4"])))
        for c in range(ncol):
            ax[r, c].axis("off")
            if r == 0:
                ax[r, c].set_title((["input"] + names)[c], fontsize=7.5)
    fig.suptitle("layer4 PCA (first 3 components as RGB; PCA fitted per image)", fontsize=10)
    plt.tight_layout()
    fig.savefig("fig_layer4_pca_with_dn.png", dpi=150)
    plt.close(fig)

    # variant-vs-variant similarity of layer maps (Pearson corr of channel-mean maps, mean over 4 images)
    print("\nPearson corr of layer4 channel-mean maps (mean over 4 images):")
    allm = names
    print(" " * 24 + " ".join("%7s" % n[:7] for n in allm))
    for a_ in allm:
        row = []
        for b_ in allm:
            cs = [np.corrcoef(mf.heat(maps[(i, a_)]["layer4"]).ravel(), mf.heat(maps[(i, b_)]["layer4"]).ravel())[0, 1] for i in IMGS]
            row.append("%7.2f" % np.mean(cs))
        print("%-24s" % a_, " ".join(row))


if __name__ == "__main__":
    make_probe()
    models = {n: mf.load_d2(RUNS[n][0]) for n in RUNS}
    models["random init"] = mf.random_init()
    names = list(models)
    maps = collect_maps(models)
    layer_figs(maps, names)
    layer4_figs(maps, names)
