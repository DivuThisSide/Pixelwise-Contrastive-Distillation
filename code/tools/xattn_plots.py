#!/usr/bin/env python
"""Figures + tables for the cross-attention study, from the files the runs/analyses write (no GPU needed).

    python tools/xattn_plots.py runs --out figs            # PNGs + printed tables
    (or import it in the notebook: from xattn_plots import *)

Inputs under RUNS_DIR:  cka_e<E>_s<S>.json (tools/cka_analysis.py), <run>/xattn_control.json (tools/xattn_control.py),
<run>/train_log.txt (xattn_ratio per epoch), <run>/linear_probe.json.
Every figure is printed next to its numbers (table), so nothing relies on color alone.
"""
import glob
import json
import os
import re
import sys

import matplotlib
import matplotlib.pyplot as plt

# fixed variant -> color/label mapping (color follows the variant, never its rank or which runs exist).
# Categorical slots 1-6 of the validated reference palette; "untrained" is a neutral gray floor.
VARIANTS = [
    ("pcd_nomhsa", "no attention", "#2a78d6"),
    ("pcd", "self-attention (PCD)", "#eb6834"),
    ("pcd_xattn", "self + cross-attention", "#1baf7a"),
    ("pcd_xattn_leak", "cross-attn, k/v = target (leak)", "#eda100"),
    ("pcd_xattn_drop", "cross-attn, 50% drop", "#e87ba4"),
    ("pcd_xattn_nomhsa", "cross-attn only", "#008300"),
    ("untrained", "untrained student (floor)", "#8a8a85"),
]
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#5f5f5a", "#e4e3df", "#fcfcfb"


def variant_of(run_name):
    base = re.sub(r"_e\d+_s\d+$", "", run_name)
    for key, label, color in VARIANTS:
        if base == key:
            return key, label, color
    return base, base, "#8a8a85"


def style():
    matplotlib.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11,
        "axes.titleweight": "bold", "legend.frameon": False,
    })


def _order(names):
    rank = {k: i for i, (k, _, _) in enumerate(VARIANTS)}
    return sorted(names, key=lambda n: (rank.get(variant_of(n)[0], 99), n))


# ---------------------------------------------------------------- CKA
def load_cka(runs_dir):
    files = sorted(glob.glob(os.path.join(runs_dir, "cka_e*_s*.json")))
    return {os.path.basename(f): json.load(open(f)) for f in files}


def cka_table(cka, level="pixel", target="T_t"):
    """rows: (run, label, backbone cka, backbone std, final stage, final cka, final std, gap)"""
    rows = []
    for run in _order(cka["runs"]):
        r = cka["runs"][run]
        stages = [k.split("|")[0] for k in r if k.endswith(f"|{target}|{level}")]
        final = stages[-1]
        bb, fin = r[f"backbone|{target}|{level}"], r[f"{final}|{target}|{level}"]
        rows.append((run, variant_of(run)[1], bb["cka"], bb["chunk_std"], final, fin["cka"], fin["chunk_std"],
                     fin["cka"] - bb["cka"]))
    return rows


def print_cka(cka):
    for level in ("pixel", "image"):
        for target, tname in (("T_raw", "teacher backbone"), ("T_t", "teacher target t")):
            print(f"\nCKA vs {tname}, {level}-level ({cka['images']} held-out images, +- std over {cka['chunks']} chunks)")
            print(f"{'variant':34s} {'backbone (kept)':>17s} {'final stage (discarded)':>26s} {'final - backbone':>17s}")
            for run, label, b, bs, fst, f, fs, gap in cka_table(cka, level, target):
                print(f"{label:34s} {b:9.3f} +- {bs:.3f} {fst:>9s} {f:7.3f} +- {fs:.3f} {gap:+17.3f}")


def plot_cka(cka, target="T_t", title_suffix=""):
    """Dumbbell per variant: backbone CKA (filled, kept for fine-tuning) -> final-stage CKA (hollow, discarded).
    Small multiples for pixel- and image-level."""
    style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.55 * len(cka["runs"]) + 1.6), sharey=True)
    for ax, level in zip(axes, ("pixel", "image")):
        rows = cka_table(cka, level, target)
        for y, (run, label, b, bs, fst, f, fs, gap) in enumerate(rows):
            color = variant_of(run)[2]
            ax.plot([b, f], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
            ax.errorbar(b, y, xerr=bs, fmt="o", ms=8, color=color, mec=SURFACE, mew=2, ecolor=color, zorder=3)
            ax.errorbar(f, y, xerr=fs, fmt="o", ms=8, mfc=SURFACE, color=color, mew=2, ecolor=color, zorder=3)
            ax.annotate(f"{b:.2f}", (b, y), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8,
                        color=INK)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[1] for r in rows])
        ax.set_xlim(0, 1.02)
        ax.set_xlabel(f"linear CKA vs teacher {'backbone map' if target == 'T_raw' else 'target t'}")
        ax.set_title(f"{level}-level")
        ax.grid(axis="y", visible=False)
    axes[0].invert_yaxis()  # once: the panels share y, so inverting each would cancel out
    axes[0].plot([], [], "o", color=MUTED, ms=8, mec=SURFACE, mew=2, label="backbone (kept for fine-tuning)")
    axes[0].plot([], [], "o", mfc=SURFACE, color=MUTED, ms=8, mew=2, label="final stage before loss (discarded)")
    fig.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(f"How teacher-like is each stage?{title_suffix}", y=1.07, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- fresh-block control
def load_controls(runs_dir):
    out = {}
    for f in sorted(glob.glob(os.path.join(runs_dir, "*", "xattn_control.json"))):
        out[os.path.basename(os.path.dirname(f))] = json.load(open(f))
    return {k: out[k] for k in _order(out)}


def print_controls(ctl):
    print(f"\n{'backbone':34s} {'identity':>9s} {'trained':>9s} {'fresh@0':>9s} {'fresh@end':>10s} {'steps to trained':>17s}")
    for run, c in ctl.items():
        ref, curve = c["reference"], c["fresh_curve"]
        tr = f"{ref['trained']:.4f}" if "trained" in ref else "-"
        hit = c.get("steps_to_match_trained", "-")
        print(f"{variant_of(run)[1]:34s} {ref['identity']:9.4f} {tr:>9s} {curve[0]['loss']:9.4f} "
              f"{curve[-1]['loss']:10.4f} {str(hit if hit is not None else 'not reached'):>17s}")


def plot_controls(ctl):
    """One panel per backbone (shared y): fresh block's held-out loss vs steps, with the identity (no block) and
    the run's own trained block as reference lines."""
    style()
    n = max(len(ctl), 1)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.4), sharey=True, squeeze=False)
    for ax, (run, c) in zip(axes[0], ctl.items()):
        color = variant_of(run)[2]
        steps = [p["step"] for p in c["fresh_curve"]]
        loss = [p["loss"] for p in c["fresh_curve"]]
        ax.plot(steps, loss, color=color, lw=2, marker="o", ms=4, label="fresh block (training)")
        ax.axhline(c["reference"]["identity"], color=MUTED, lw=1.5, ls="--", label="no block (identity)")
        if "trained" in c["reference"]:
            ax.axhline(c["reference"]["trained"], color=color, lw=1.5, ls=":", label="trained block")
        ax.annotate(f"{loss[-1]:.3f}", (steps[-1], loss[-1]), textcoords="offset points", xytext=(-10, 4),
                    ha="right", va="bottom", fontsize=8)
        ax.set_title(f"{variant_of(run)[1]} backbone")
        ax.set_xlabel("steps (only the fresh block trains)")
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("held-out PCD loss")
    handles, labels = [], []
    for ax in axes[0]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h), labels.append(l)
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- training-time xattn_ratio
def load_ratio(runs_dir):
    """run -> [(epoch, mean xattn_ratio over the epoch's logged lines)]"""
    out = {}
    for f in glob.glob(os.path.join(runs_dir, "*", "train_log.txt")):
        per = {}
        for line in open(f, errors="ignore"):
            m = re.search(r"epoch: \[(\d+)/\d+\].*xattn_ratio: ([0-9.eE+-]+)", line)
            if m:
                per.setdefault(int(m.group(1)), []).append(float(m.group(2)))
        if per:
            out[os.path.basename(os.path.dirname(f))] = [(e, sum(v) / len(v)) for e, v in sorted(per.items())]
    return {k: out[k] for k in _order(out)}


def plot_ratio(ratio):
    style()
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for run, pts in ratio.items():
        key, label, color = variant_of(run)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, lw=2, label=label)
        ax.annotate(label, pts[-1], textcoords="offset points", xytext=(4, 0), va="center", fontsize=8, color=INK)
    ax.set_xlabel("epoch")
    ax.set_ylabel("||cross-attn branch|| / ||input||")
    ax.set_title("How much the cross-attention block adds during training")
    ax.set_ylim(bottom=0)
    ax.grid(axis="x", visible=False)
    if len(ratio) > 1:
        ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- linear probe
def probe_rows(runs_dir):
    rows = []
    for f in glob.glob(os.path.join(runs_dir, "*", "linear_probe.json")):
        run = os.path.basename(os.path.dirname(f))
        r = json.load(open(f))
        rows.append((run, variant_of(run)[1], r["protocol"], r["final_top1"]))
    return [r for n in _order([r[0] for r in rows]) for r in rows if r[0] == n]


def print_probe(runs_dir):
    print(f"\n{'variant':34s} {'run':28s} {'probe':20s} {'top-1 (final epoch)':>20s}")
    for run, label, proto, top1 in probe_rows(runs_dir):
        print(f"{label:34s} {run:28s} {proto:20s} {top1:20.2f}")


def main():
    runs_dir = sys.argv[1] if len(sys.argv) > 1 else "runs"
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "figs"
    os.makedirs(out, exist_ok=True)
    for name, cka in load_cka(runs_dir).items():
        print(f"===== {name}")
        print_cka(cka)
        for target in ("T_t", "T_raw"):
            p = os.path.join(out, f"{name[:-5]}_{target}.png")
            plot_cka(cka, target).savefig(p, dpi=150, bbox_inches="tight")
            print("saved", p)
    ctl = load_controls(runs_dir)
    if ctl:
        print_controls(ctl)
        plot_controls(ctl).savefig(os.path.join(out, "xattn_control.png"), dpi=150, bbox_inches="tight")
    ratio = load_ratio(runs_dir)
    if ratio:
        plot_ratio(ratio).savefig(os.path.join(out, "xattn_ratio.png"), dpi=150, bbox_inches="tight")
    print_probe(runs_dir)


if __name__ == "__main__":
    main()
