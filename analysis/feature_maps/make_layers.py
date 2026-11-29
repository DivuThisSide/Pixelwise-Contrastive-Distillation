"""Layer-by-layer (layer1..layer4) channel-mean feature maps for every variant, one figure per image."""
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import make_figs as mf   # reuses the NumPy ResNet-18 forward pass, weight loader and RUNS dict

if __name__ == "__main__":
    models = {k: mf.load_d2(v) for k, v in mf.RUNS.items()}
    models["random init"] = mf.random_init()
    names = list(models)
    imgs = {"corn": "paper_img1.png", "train": "paper_img2.png", "pizza": "paper_img3.png", "bus": "bus.jpg"}
    cmap = plt.get_cmap("YlGnBu_r")
    layers = ["layer1", "layer2", "layer3", "layer4"]
    res = {"layer1": "112x112", "layer2": "56x56", "layer3": "28x28", "layer4": "14x14"}
    stats = {}
    for iname, ipath in imgs.items():
        x = mf.prep(ipath)
        fig = plt.figure(figsize=(2.0 * 5 + 0.4, 2.0 * len(names) + 0.8))
        gs = fig.add_gridspec(len(names), 5, width_ratios=[1.0, 1, 1, 1, 1])
        a0 = fig.add_subplot(gs[:, 0])
        a0.imshow(Image.open(ipath).convert("RGB").resize((244, 244)))
        a0.axis("off")
        a0.set_title("input", fontsize=9)
        for r, n in enumerate(names):
            feats = mf.forward(models[n], x)
            for c, L in enumerate(layers):
                ax = fig.add_subplot(gs[r, 1 + c])
                h = mf.heat(feats[L])
                ax.imshow(cmap(mf.up(h))[..., :3])
                ax.set_xticks([]); ax.set_yticks([])
                if r == 0:
                    ax.set_title(f"{L} ({res[L]})", fontsize=9)
                if c == 0:
                    ax.set_ylabel(n, fontsize=8)
                stats[(iname, n, L)] = h
        fig.suptitle(f"layer-by-layer channel-mean maps: {iname} (light = high activation, each map min-max normalised)", fontsize=10)
        fig.tight_layout()
        fig.savefig(f"fig_layers_{iname}.png", dpi=130)
        plt.close(fig)
        print("saved", iname, flush=True)

    # how similar are the variants to PCD at each depth (Pearson r of maps, resized to 14x14 for comparability)
    def small(h, n=14):
        return np.asarray(Image.fromarray((h * 255).astype(np.uint8)).resize((n, n), Image.BILINEAR), np.float32).ravel()
    print("\ncorr of channel-mean map with plain PCD, mean over 4 images:")
    print("%-22s" % "", *[f"{L:>8}" for L in layers])
    for n in names[1:]:
        row = []
        for L in layers:
            cs = [np.corrcoef(small(stats[(i, "PCD (e20)", L)]), small(stats[(i, n, L)]))[0, 1] for i in imgs]
            row.append(f"{np.mean(cs):8.2f}")
        print("%-22s" % n, *row)
