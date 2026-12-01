"""High-resolution charts for the team slides (slide 7: 70% recovery stages; slide 11: one-shot sparsity curves).

Run from the repository root: python figures/slides/make_slide_charts.py
Numbers are four-region LFW means over scoring seeds 42-44 from results/pruning/{oneshot_grid,bnrecal_grid,finetune_grid}.
Colours match the slide theme."""
import numpy as np
from matplotlib.figure import Figure

BG, INK, MUTED, GRID = "#FAF9F5", "#1F2A2E", "#5B6468", "#E6E6E0"
SLATE, TEAL, BROWN, MAUVE, NAVY = "#738C96", "#006E68", "#AD6D2D", "#925776", "#526882"
OUT = "figures/slides/"
FONT = {"family": "DejaVu Sans"}


def style(ax):
    ax.set_facecolor(BG)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#C9CBC4")
    ax.tick_params(colors=MUTED, labelsize=11, length=0)
    ax.yaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)


# slide 7: 70% sparsity, three stages (four-region LFW mean, mean over scoring seeds 42-44)
stages = ["One-shot", "BN refresh only", "One epoch of fine-tuning"]
series = [("OAGP α = 0.50", SLATE, [55.63, 82.08, 95.16]),
          ("Condition-Max", TEAL, [56.44, 83.07, 95.17]),
          ("Magnitude", BROWN, [86.68, 92.84, 95.18])]
fig = Figure(figsize=(12, 3.4), facecolor=BG)          # element aspect 3.54 : 1
ax = fig.subplots()
style(ax)
x = np.arange(len(stages))
w = 0.26
for k, (name, color, vals) in enumerate(series):
    bars = ax.bar(x + (k - 1) * (w + 0.012), vals, w, color=color, label=name, zorder=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.2f}", ha="center", va="bottom",
                fontsize=11.5, color=INK, fontweight="bold")
ax.set_xticks(x, stages, fontsize=12.5, color=INK)
ax.set_ylim(0, 104)
ax.set_yticks(range(0, 101, 20))
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False, fontsize=12,
          handlelength=1.0, handleheight=1.0, labelcolor=INK)
fig.tight_layout(pad=0.4)
fig.savefig(OUT + "bn_refresh_70.png", dpi=250, facecolor=BG)

# slide 11: one-shot accuracy across sparsity
sp = [50, 60, 70, 80, 90]
lines = [("Magnitude", BROWN, [94.93, 93.21, 86.68, 67.83, 58.58]),
         ("Occ-Taylor", MAUVE, [93.73, 79.25, 59.47, 58.91, 54.80]),
         ("Condition-Max", TEAL, [93.76, 78.79, 56.44, 57.36, 53.80]),
         ("OAGP (α = 0.50)", NAVY, [92.82, 73.25, 55.63, 54.63, 53.73])]
fig = Figure(figsize=(12, 3.9), facecolor=BG)          # element aspect 3.06 : 1
ax = fig.subplots()
style(ax)
for name, color, vals in lines:
    ax.plot(sp, vals, color=color, lw=2.6, marker="o", ms=6.5, label=name, zorder=3,
            markeredgecolor=BG, markeredgewidth=1.5)
ax.set_xticks(sp, [f"{s}%" for s in sp], fontsize=12.5, color=INK)
ax.set_xlim(47, 93)
ax.set_ylim(50, 100)
ax.set_xlabel("Weights pruned per eligible layer", fontsize=11.5, color=MUTED, labelpad=6)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=4, frameon=False, fontsize=12,
          labelcolor=INK)
fig.tight_layout(pad=0.4)
fig.savefig(OUT + "oneshot_sparsity.png", dpi=250, facecolor=BG)
print("ok")
