"""Figures for the post-presentation follow-ups (repeated BN refresh, random-image controls, extended ROF).

    python scripts/plot_post_presentation.py

Reads results/pruning/bnrepeat_grid/metrics_long.csv and results/pruning/rof_extended/metrics_long.csv and writes
PNG figures to results/pruning/post_presentation/.
"""
from pathlib import Path

import matplotlib
import pandas as pd
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/pruning/post_presentation"
matplotlib.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]

INK, MUTED, GRID = "#1F2933", "#5B6670", "#E8ECEF"
# Same colours and markers as src/occprune/prune_report.py; the two random-image controls are grey and dashed.
STYLE = {"random": ("#2a78d6", "o", "-"), "magnitude": ("#eb6834", "s", "-"), "clean_taylor": ("#1baf7a", "^", "-"),
         "occ_taylor": ("#eda100", "v", "-"), "oagp_max": ("#6250d6", "X", "-"),
         "shuffled_taylor": ("#5B6670", "D", "--"), "noise_taylor": ("#9AA5B1", "o", "--")}
LABEL = {"random": "Random", "magnitude": "Magnitude", "clean_taylor": "Clean-Taylor", "occ_taylor": "Occ-Taylor",
         "oagp_max": "Condition-Max", "shuffled_taylor": "Shuffled-Taylor", "noise_taylor": "Noise-Taylor"}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#C9D1D8")
    ax.tick_params(colors=MUTED, labelsize=10)
    ax.yaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)


def lfw_sparsity():
    df = pd.read_csv(ROOT / "results/pruning/bnrepeat_grid/metrics_long.csv")
    df = df[df.checkpoint_seed == 42]
    dense = df[(df.method == "dense") & (df.stage == "one_shot")].acc.mean()
    fig = Figure(figsize=(10, 4), facecolor="white")
    axes = fig.subplots(1, 2, sharey=True)
    for ax, stage, title in zip(axes, ("one_shot", "bn_recal"),
                                ("One-shot", "After BN refresh (mean of 5 photo draws)")):
        style(ax)
        ax.axhline(dense, color="#8a8a85", lw=1.2, ls=":", zorder=1)
        ax.text(90, dense + 0.8, "Dense-Aug", ha="right", va="bottom", fontsize=9, color=MUTED)
        for m, (color, marker, ls) in STYLE.items():
            d = df[(df.method == m) & (df.stage == stage)]
            # average draws within a scoring seed first, then over scoring seeds
            r = d.groupby(["sparsity", "scoring_seed"]).acc.mean().groupby("sparsity").mean()
            ax.plot(100 * r.index, r.values, color=color, marker=marker, ms=6, lw=2, ls=ls, label=LABEL[m],
                    zorder=3)
        ax.set_title(title, fontsize=11.5, color=INK, loc="left")
        ax.set_xticks([50, 60, 70, 80, 90], [f"{s}%" for s in (50, 60, 70, 80, 90)])
        ax.set_xlabel("Sparsity", color=MUTED, fontsize=10)
    axes[0].set_ylabel("LFW four-region accuracy (%)", color=MUTED, fontsize=10)
    axes[0].set_ylim(45, 100)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=7, frameon=False, fontsize=9.5, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / "lfw_controls_bn_refresh.png", dpi=200)


def rof_auc():
    df = pd.read_csv(ROOT / "results/pruning/rof_extended/metrics_long.csv")
    dense = df[(df.method == "dense") & (df.stage == "one_shot")]
    settings = [(0.5, "one_shot", "50%\none-shot"), (0.5, "bn_recal", "50%\nBN refresh"),
                (0.7, "one_shot", "70%\none-shot"), (0.7, "bn_recal", "70%\nBN refresh"),
                (0.7, "fine_tuned", "70%\n1-epoch fine-tune")]
    methods = [m for m in STYLE if m != "random"]
    fig = Figure(figsize=(11, 4.2), facecolor="white")
    axes = fig.subplots(1, 2, sharey=True)
    w = 0.13
    for ax, cond, title in zip(axes, ("masked_auc", "sunglasses_auc"), ("Real face masks", "Real sunglasses")):
        style(ax)
        dv = dense[cond].mean()
        ax.axhline(dv, color="#8a8a85", lw=1.2, ls=":", zorder=1)
        ax.text(len(settings) - 0.55, dv + 0.6, f"Dense-Aug {dv:.1f}", ha="right", va="bottom", fontsize=9,
                color=MUTED)
        ax.set_xlim(-0.5, len(settings) - 0.5)
        for k, m in enumerate(methods):
            xs, ys = [], []
            for i, (sp, stage, _) in enumerate(settings):
                d = df[(df.method == m) & (df.sparsity == sp) & (df.stage == stage)]
                if len(d):
                    xs.append(i + (k - (len(methods) - 1) / 2) * w)
                    ys.append(d[cond].mean())
            color, _, ls = STYLE[m]
            ax.bar(xs, ys, w * 0.92, color=color, label=LABEL[m], zorder=3,
                   hatch="///" if ls == "--" else None, edgecolor="white" if ls == "--" else color, lw=0)
        ax.set_xticks(range(len(settings)), [s[2] for s in settings], fontsize=9.5, color=INK)
        ax.set_title(title, fontsize=11.5, color=INK, loc="left")
        ax.set_ylim(40, 100)
    axes[0].set_ylabel("ROC AUC (%)", color=MUTED, fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=9.5, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "rof_auc.png", dpi=200)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    lfw_sparsity()
    rof_auc()
    print(f"Wrote figures to {OUT}")
