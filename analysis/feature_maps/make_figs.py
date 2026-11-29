"""Layer4 feature-map visualisation of PCD-pretrained ResNet-18 variants (reproduces Fig. 3 of the PCD paper's
appendix for our own runs). Pure NumPy forward pass, no GPU / PyTorch needed.

usage: python3 -I make_figs.py
"""
import pickle
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view

UP = "/mnt/user-data/uploads/dl_proj"
RUNS = {
    "PCD (e20)": f"{UP}/results_region_ablation_e20_s0/runs/pcd_e20_s0/r18_backbone_d2.pkl",
    "PCD-region (e20)": f"{UP}/results_region_ablation_e20_s0/runs/pcd_region_e20_s0/r18_backbone_d2.pkl",
    "PCD-region k=1 (e20)": f"{UP}/results_region_ablation_e20_s0/runs/pcd_region_k1_e20_s0/r18_backbone_d2.pkl",
    "PCD-xattn (e30)": f"{UP}/pcd/cross_attention_results/pcd_xattn_e30_s0/r18_backbone_d2.pkl",
}
SIZE = 448  # 448 input -> 14x14 layer4 map
MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]


def load_d2(path, undo_scale=0.25):
    m = pickle.load(open(path, "rb"))["model"]
    # export_backbone.py --d2 --scale 0.25 multiplied every 4-D (conv) weight by 0.25: undo it
    return {k: (v.astype(np.float32) / undo_scale if v.ndim == 4 else v.astype(np.float32)) for k, v in m.items()}


def random_init(seed=0):
    rng = np.random.default_rng(seed)
    ref = load_d2(RUNS["PCD (e20)"])
    out = {}
    for k, v in ref.items():
        if k.endswith("conv1.weight") or k.endswith("conv2.weight") or k.endswith("shortcut.weight") or k == "stem.conv1.weight":
            o, i, kh, kw = v.shape
            out[k] = rng.normal(0, np.sqrt(2.0 / (o * kh * kw)), v.shape).astype(np.float32)
        elif k.endswith("running_mean") or k.endswith("bias"):
            out[k] = np.zeros_like(v)
        else:  # weight(bn)=1, running_var=1
            out[k] = np.ones_like(v)
    return out


def conv(x, w, stride, pad):
    O, C, kh, kw = w.shape
    if pad:
        x = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    win = sliding_window_view(x, (kh, kw), axis=(1, 2))[:, ::stride, ::stride]  # C,Ho,Wo,kh,kw
    _, Ho, Wo = win.shape[:3]
    cols = win.transpose(1, 2, 0, 3, 4).reshape(Ho * Wo, -1)
    return (cols @ w.reshape(O, -1).T).T.reshape(O, Ho, Wo)


def bn(x, p, name, eps=1e-5):
    g, b, m, v = (p[f"{name}.{s}"] for s in ("weight", "bias", "running_mean", "running_var"))
    return (x - m[:, None, None]) / np.sqrt(v[:, None, None] + eps) * g[:, None, None] + b[:, None, None]


def maxpool(x):
    x = np.pad(x, ((0, 0), (1, 1), (1, 1)), constant_values=-np.inf)
    return sliding_window_view(x, (3, 3), axis=(1, 2))[:, ::2, ::2].max((-1, -2))


def forward(p, img):
    """img: (3,H,W) normalised. returns dict stage-> activation (after final ReLU of each stage)."""
    x = np.maximum(bn(conv(img, p["stem.conv1.weight"], 2, 3), p, "stem.conv1.norm"), 0)
    x = maxpool(x)
    feats = {}
    for s in (2, 3, 4, 5):
        for b in (0, 1):
            n = f"res{s}.{b}"
            stride = 2 if (s > 2 and b == 0) else 1
            y = np.maximum(bn(conv(x, p[f"{n}.conv1.weight"], stride, 1), p, f"{n}.conv1.norm"), 0)
            y = bn(conv(y, p[f"{n}.conv2.weight"], 1, 1), p, f"{n}.conv2.norm")
            sc = bn(conv(x, p[f"{n}.shortcut.weight"], stride, 0), p, f"{n}.shortcut.norm") if f"{n}.shortcut.weight" in p else x
            x = np.maximum(y + sc, 0)
        feats[f"layer{s - 1}"] = x
    return feats


def prep(path):
    im = Image.open(path).convert("RGB").resize((SIZE, SIZE), Image.BICUBIC)
    return ((np.asarray(im, np.float32).transpose(2, 0, 1) / 255.0) - MEAN) / STD


def heat(f):  # channel-mean activation, min-max normalised
    h = f.mean(0)
    return (h - h.min()) / (h.max() - h.min() + 1e-8)


def pca_rgb(f):
    C, H, W = f.shape
    X = f.reshape(C, -1).T
    X = X - X.mean(0)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    Z = X @ Vt[:3].T
    lo, hi = np.percentile(Z, 2, 0), np.percentile(Z, 98, 0)
    return np.clip((Z - lo) / (hi - lo + 1e-8), 0, 1).reshape(H, W, 3)


def up(a, n=244):
    if a.ndim == 2:
        im = Image.fromarray((a * 255).astype(np.uint8)).resize((n, n), Image.BICUBIC)
        return np.asarray(im, np.float32) / 255.0
    return np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize((n, n), Image.BICUBIC), np.float32) / 255.0


if __name__ == "__main__":
    models = {k: load_d2(v) for k, v in RUNS.items()}
    models["random init"] = random_init()
    imgs = {"corn": "paper_img1.png", "train": "paper_img2.png", "pizza": "paper_img3.png", "bus": "bus.jpg"}
    paper = Image.open("/mnt/user-data/uploads/f324b620-image.png").convert("RGB")
    paper_cols = {  # the paper's own PCD / vectorised-PCD layer4 maps for the three COCO images
        "corn": [paper.crop((162, 154, 285, 276)), paper.crop((286, 154, 408, 276))],
        "train": [paper.crop((162, 276, 285, 398)), paper.crop((286, 276, 408, 398))],
        "pizza": [paper.crop((162, 398, 285, 520)), paper.crop((286, 398, 408, 520))],
    }
    heats, pcas, l3 = {}, {}, {}
    for iname, ipath in imgs.items():
        x = prep(ipath)
        for mname, p in models.items():
            f = forward(p, x)
            heats[(iname, mname)] = heat(f["layer4"])
            pcas[(iname, mname)] = pca_rgb(f["layer4"])
            print(iname, mname, f["layer4"].shape, "mean act %.3f" % f["layer4"].mean(), flush=True)

    cmap = plt.get_cmap("YlGnBu_r")
    names = list(models)

    # ---- Figure 1: channel-mean heatmaps, same layout as paper Fig. 3 (+ paper's own columns for reference)
    rows = ["corn", "train", "pizza"]
    ncol = 1 + 2 + len(names)
    fig, ax = plt.subplots(len(rows), ncol, figsize=(2.1 * ncol, 2.1 * len(rows) + 0.7))
    heads = ["input", "paper: PCD", "paper: vectorized"] + [f"ours: {n}" for n in names]
    for r, iname in enumerate(rows):
        panels = [Image.open(imgs[iname]).convert("RGB").resize((244, 244))] + [im.resize((244, 244)) for im in paper_cols[iname]]
        for c, pnl in enumerate(panels):
            ax[r, c].imshow(pnl)
        for j, n in enumerate(names):
            ax[r, 3 + j].imshow(cmap(up(heats[(iname, n)]))[..., :3])
        for c in range(ncol):
            ax[r, c].axis("off")
            if r == 0:
                ax[r, c].set_title(heads[c], fontsize=8)
    fig.suptitle("layer4 channel-mean feature maps (448x448 input -> 14x14), light = high activation", fontsize=10)
    plt.tight_layout()
    fig.savefig("fig_layer4_heatmaps.png", dpi=160)
    plt.close(fig)

    # ---- Figure 2: PCA-RGB of layer4 (per-image PCA, 512-d -> 3), all four images, our variants only
    rows = ["corn", "train", "pizza", "bus"]
    ncol = 1 + len(names)
    fig, ax = plt.subplots(len(rows), ncol, figsize=(2.2 * ncol, 2.2 * len(rows) + 0.7))
    for r, iname in enumerate(rows):
        ax[r, 0].imshow(Image.open(imgs[iname]).convert("RGB").resize((244, 244)))
        for j, n in enumerate(names):
            ax[r, 1 + j].imshow(up(pcas[(iname, n)]))
        for c in range(ncol):
            ax[r, c].axis("off")
            if r == 0:
                ax[r, c].set_title(["input"] + names and (["input"] + names)[c], fontsize=8)
    fig.suptitle("layer4 PCA (first 3 components as RGB)", fontsize=10)
    plt.tight_layout()
    fig.savefig("fig_layer4_pca.png", dpi=160)
    plt.close(fig)

    # ---- numbers: how similar are the variants' maps to each other (Pearson corr of the heatmaps)
    print("\nPearson corr of channel-mean maps between variants (mean over 4 images):")
    ns = [n for n in names]
    for a in ns:
        row = []
        for b in ns:
            cs = [np.corrcoef(heats[(i, a)].ravel(), heats[(i, b)].ravel())[0, 1] for i in imgs]
            row.append("%5.2f" % np.mean(cs))
        print("%-22s" % a, " ".join(row))
