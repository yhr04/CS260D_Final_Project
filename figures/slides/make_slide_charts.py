"""High-resolution charts for the team slides (slide 7: 70% recovery stages; slide 11: one-shot sparsity curves).

Run from the repository root: python figures/slides/make_slide_charts.py
Numbers are four-region LFW means over scoring seeds 42-44 from results/pruning/{oneshot_grid,bnrecal_grid,finetune_grid}.
Colours match the slide theme."""
import matplotlib
import numpy as np
from matplotlib.figure import Figure

# Segoe UI is the closest installed match to the slides' Inter; DejaVu Sans fills in missing glyphs (∂, ℓ)
matplotlib.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]

BG, INK, MUTED, GRID = "#FFFFFF", "#1F2933", "#5B6670", "#E8ECEF"
SLATE, TEAL, BROWN, MAUVE, NAVY = "#8BB8E8", "#2774AE", "#5F6B76", "#003B5C", "#8BB8E8"   # UCLA palette: ours blue, baselines grey
GREYDOT = "#9AA5B1"
OUT = "figures/slides/"
FONT = {"family": "DejaVu Sans"}


def style(ax):
    ax.set_facecolor(BG)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#D5DCE2")
    ax.tick_params(colors=MUTED, labelsize=11, length=0)
    ax.yaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)


# slide 7: 70% sparsity, three stages (four-region LFW mean, mean over scoring seeds 42-44)
stages = ["One-shot", "BN refresh only", "One epoch of fine-tuning"]
series = [("OAGP (α = 0.5)", SLATE, [55.63, 82.08, 95.16]),
          ("Condition-Max", TEAL, [56.44, 83.07, 95.17]),
          ("Magnitude", BROWN, [86.68, 92.84, 95.18])]
fig = Figure(figsize=(9, 2.55), facecolor=BG)          # element aspect 3.54 : 1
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
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, fontsize=12,
          handlelength=1.0, handleheight=1.0, labelcolor=INK)
fig.tight_layout(pad=0.4)
fig.savefig(OUT + "bn_refresh_70.png", dpi=333, facecolor=BG)

# slide 11: one-shot accuracy across sparsity
sp = [50, 60, 70, 80, 90]
lines = [("Magnitude", BROWN, [94.93, 93.21, 86.68, 67.83, 58.58]),
         ("Occ-Taylor", MAUVE, [93.73, 79.25, 59.47, 58.91, 54.80]),
         ("Condition-Max", TEAL, [93.76, 78.79, 56.44, 57.36, 53.80]),
         ("OAGP (α = 0.5)", NAVY, [92.82, 73.25, 55.63, 54.63, 53.73])]
fig = Figure(figsize=(9, 2.925), facecolor=BG)          # element aspect 3.06 : 1
ax = fig.subplots()
style(ax)
for name, color, vals in lines:
    ax.plot(sp, vals, color=color, lw=2.6, marker="o", ms=6.5, label=name, zorder=3,
            markeredgecolor=BG, markeredgewidth=1.5)
ax.set_xticks(sp, [f"{s}%" for s in sp], fontsize=12.5, color=INK)
ax.set_xlim(47, 93)
ax.set_ylim(50, 100)
ax.set_xlabel("Weights pruned per eligible layer", fontsize=11.5, color=MUTED, labelpad=6)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.33), ncol=4, frameon=False, fontsize=12,
          labelcolor=INK)
fig.tight_layout(pad=0.4)
fig.savefig(OUT + "oneshot_sparsity.png", dpi=333, facecolor=BG)

# dense baselines (seed 42, LFW): Dense-Clean vs Dense-Aug per condition, from results/baseline_table_seed42.md
rows = [("Clean", 98.88, 98.72, "seen"),
        ("Square 10%", 97.08, 98.77, "seen"), ("Square 30%", 83.73, 96.52, "seen"),
        ("Square 50%", 65.62, 90.65, "seen"),
        ("Eyes", 92.77, 96.93, "held"), ("Mouth + nose", 90.10, 96.02, "held"),
        ("Upper half", 92.00, 94.87, "held"), ("Lower half", 86.30, 94.83, "held")]
fig = Figure(figsize=(9, 3.0), facecolor=BG)           # element aspect about 3 : 1
ax = fig.subplots()
style(ax)
ax.yaxis.grid(False)
ax.xaxis.grid(True, color=GRID, lw=1)
ax.spines["bottom"].set_visible(False)
# top-down positions: a heading row above each group
heads = [(1.15, "Square masks (training used 10–30%)"), (5.45, "Held-out regions (never seen in training)")]
y = np.array([0, 2.15, 3.15, 4.15, 6.45, 7.45, 8.45, 9.45], dtype=float)
XMAX = 108
for (name, clean, aug, _), yi in zip(rows, y):
    ax.plot([clean, aug], [yi, yi], color="#D5DCE2", lw=3, zorder=2, solid_capstyle="round")
    ax.scatter([clean], [yi], s=95, color=GREYDOT, zorder=3, edgecolor=BG, linewidth=1.5)
    ax.scatter([aug], [yi], s=95, color=TEAL, zorder=4, edgecolor=BG, linewidth=1.5)
    for v, side in ((min(clean, aug), "left"), (max(clean, aug), "right")):
        is_aug = v == aug
        ax.text(v - 0.6 if side == "left" else v + 0.6, yi, f"{v:.1f}", ha="right" if side == "left" else "left",
                va="center", fontsize=11, color=TEAL if is_aug else MUTED,
                fontweight="bold" if is_aug else "normal")
    ax.text(XMAX - 0.3, yi, f"{aug - clean:+.1f}".replace("-", "−"), ha="right", va="center", fontsize=11.5,
            color=INK, fontweight="bold")
ax.set_yticks(y, [r[0] for r in rows], fontsize=12, color=INK)
for yh, label in heads:
    ax.text(60.4, yh, label, ha="left", va="center", fontsize=11, color=TEAL, fontweight="bold")
ax.text(XMAX - 0.3, -0.95, "Aug − Clean", ha="right", va="center", fontsize=10.5, color=MUTED)
ax.set_xlim(60, XMAX)
ax.set_xticks(range(60, 101, 10), [str(v) for v in range(60, 101, 10)], fontsize=11, color=MUTED)
ax.set_ylim(10.0, -1.4)
ax.scatter([], [], s=95, color=GREYDOT, label="Dense-Clean (no masks in training)")
ax.scatter([], [], s=95, color=TEAL, label="Dense-Aug (random squares in training)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=11.5, labelcolor=INK,
          handletextpad=0.3, borderaxespad=0.1)
fig.tight_layout(pad=0.4)
fig.subplots_adjust(left=0.15)
fig.savefig(OUT + "dense_baselines.png", dpi=333, facecolor=BG)

# experiment pipeline (slide 6): four stages, left to right
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

DARK = "#003B5C"
stages = [("1", "Dense model", ["ResNet-18 + CosFace", "481K CASIA photos", "square-augmented", "→ Dense-Aug"]),
          ("2", "Score weights", ["|w·∂ℓ/∂w| per photo", "512 clean photos", "512 masked photos", "3 scoring seeds"]),
          ("3", "Prune", ["50–90% per layer", "19 conv layers", "7 methods", "same weight budget"]),
          ("4", "Evaluate", ["none / BN / FT", "6,000 LFW pairs", "probe masked only", "4 held-out regions"])]
fig = Figure(figsize=(10, 3.833), facecolor=BG)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 12)
ax.set_ylim(0, 4.6)
ax.axis("off")
w, gap, x0 = 2.62, 0.44, 0.08
for k, (num, head, lines) in enumerate(stages):
    x = x0 + k * (w + gap)
    ax.add_patch(FancyBboxPatch((x, 0.15), w, 4.3, boxstyle="round,pad=0,rounding_size=0.12",
                                facecolor="white", edgecolor="#D5DCE2", linewidth=1.5))
    ax.add_patch(FancyBboxPatch((x, 3.35), w, 1.1, boxstyle="round,pad=0,rounding_size=0.12",
                                facecolor=DARK if k != 1 else TEAL, edgecolor="none"))
    ax.add_patch(FancyBboxPatch((x, 3.35), w, 0.4, boxstyle="square,pad=0",
                                facecolor=DARK if k != 1 else TEAL, edgecolor="none"))
    ax.text(x + 0.22, 3.9, num, color="#FFD100", fontsize=22, fontweight="bold", va="center", ha="left")
    ax.text(x + 0.62, 3.9, head, color="white", fontsize=15.5, fontweight="bold", va="center", ha="left")
    for i, line in enumerate(lines):
        ax.text(x + 0.2, 2.85 - i * 0.68, line, color=INK, fontsize=14.5, va="center", ha="left")
    if k < len(stages) - 1:
        ax.add_patch(FancyArrowPatch((x + w + 0.05, 2.3), (x + w + gap - 0.05, 2.3), arrowstyle="-|>",
                                     mutation_scale=22, color="#8A9196", linewidth=2))
fig.savefig(OUT + "pipeline.png", dpi=333, facecolor=BG)
print("ok")
