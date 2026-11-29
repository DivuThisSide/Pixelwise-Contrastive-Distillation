"""Layer1..layer4 channel-mean feature maps for every PCD variant, for the three COCO images of the paper's Fig. 3
(+ one extra image), plus a per-layer similarity-to-baseline plot.
usage: python3 -I layers_fig.py     (run from the folder that holds make_figs.py and the images)
"""
import sys
sys.path.insert(0, ".")
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import make_figs as M

models = {k: M.load_d2(v) for k, v in M.RUNS.items()}
models["random init"] = M.random_init()
names = list(models)
imgs = {"corn": "paper_img1.png", "train": "paper_img2.png", "pizza": "paper_img3.png", "bus": "bus.jpg"}
layers = ["layer1", "layer2", "layer3", "layer4"]
cmap = plt.get_cmap("YlGnBu_r")

H = {}
for iname, ipath in imgs.items():
    x = M.prep(ipath)
    for mname, p in models.items():
        f = M.forward(p, x)
        for L in layers:
            H[(iname, mname, L)] = M.heat(f[L])
        print(iname, mname, {L: f[L].shape for L in layers}, flush=True)

for iname in imgs:
    fig, ax = plt.subplots(len(names), 5, figsize=(2.0 * 5, 2.0 * len(names) + 0.6))
    for r, n in enumerate(names):
        ax[r, 0].imshow(Image.open(imgs[iname]).convert("RGB").resize((244, 244)))
        ax[r, 0].set_ylabel(n, fontsize=8, rotation=0, ha="right", va="center", labelpad=6)
        for c, L in enumerate(layers):
            hm = H[(iname, n, L)]
            ax[r, c + 1].imshow(cmap(M.up(hm))[..., :3])
        for c in range(5):
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
            for s in ax[r, c].spines.values():
                s.set_visible(False)
            if r == 0:
                ax[r, c].set_title(["input", "layer1 (112x112)", "layer2 (56x56)", "layer3 (28x28)", "layer4 (14x14)"][c], fontsize=8)
    fig.suptitle(f"'{iname}': channel-mean feature map per stage (448x448 input, light = high activation)", fontsize=10)
    plt.tight_layout()
    fig.savefig(f"fig_layers_{iname}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

# --- per-layer similarity of each variant's map to the PCD baseline (Pearson corr, resized to 14x14 grid for layers 1-3)
def small(a, n=14):
    return np.asarray(Image.fromarray(a.astype(np.float32), mode="F").resize((n, n), Image.BILINEAR))

fig, ax = plt.subplots(figsize=(6.2, 4))
base = "PCD (e20)"
out = {}
for n in names:
    if n == base:
        continue
    ys = []
    for L in layers:
        cs = [np.corrcoef(small(H[(i, n, L)]).ravel(), small(H[(i, base, L)]).ravel())[0, 1] for i in imgs]
        ys.append(np.mean(cs))
    out[n] = ys
    ax.plot(range(1, 5), ys, marker="o", label=n, linestyle="--" if n == "random init" else "-")
ax.set_xticks(range(1, 5)); ax.set_xticklabels(layers)
ax.set_ylabel("Pearson corr. with PCD baseline map")
ax.set_title("Where do the variants diverge from baseline PCD?\n(channel-mean maps, mean over 4 images, 14x14 grid)", fontsize=9)
ax.axhline(0, color="gray", lw=0.6)
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.savefig("fig_layer_similarity.png", dpi=160, bbox_inches="tight")
for k, v in out.items():
    print(k, ["%.2f" % t for t in v])
