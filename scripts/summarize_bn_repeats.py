"""Summarise repeated BN refreshes, random-image Taylor controls and the second training checkpoint.

Reads prune_run result.json files and writes long / wide CSV tables plus a Markdown summary.
Primary metric: LFW accuracy averaged equally over the four held-out regions.

    python scripts/summarize_bn_repeats.py --runs results/pruning/runs/bnrepeat_grid_score4* \
        results/pruning/runs/train43_bnrecal_grid_score4* --output results/pruning/bnrepeat_grid
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REGIONS = ("eyes", "mouth_nose", "upper_half", "lower_half")
ORDER = ("random", "magnitude", "clean_taylor", "occ_taylor", "mixed_taylor", "oagp", "oagp_max",
         "shuffled_taylor", "noise_taylor")
LABEL = {"random": "Random", "magnitude": "Magnitude", "clean_taylor": "Clean-Taylor", "occ_taylor": "Occ-Taylor",
         "mixed_taylor": "Mixed-Taylor", "oagp": "OAGP (α = 0.5)", "oagp_max": "Condition-Max",
         "shuffled_taylor": "Shuffled-Taylor", "noise_taylor": "Noise-Taylor", "dense": "Dense-Aug (unpruned)"}


def four_region(entry) -> float:
    lfw = entry["metrics"]["lfw"]
    return 100 * float(np.mean([lfw[r]["acc"] for r in REGIONS]))


def long_table(run_dirs) -> pd.DataFrame:
    rows = []
    for d in run_dirs:
        r = json.loads((Path(d) / "result.json").read_text(encoding="utf-8"))
        base = {"checkpoint_seed": r["checkpoint_metadata"]["seed"], "scoring_seed": r["scoring_seed"]}
        draw0 = r["bn_recalibration"]["seed"]
        dense = [("one_shot", None, r["dense"])]
        if "dense_bn_recal" in r:
            dense.append(("bn_recal", draw0, r["dense_bn_recal"]))
        for stage, e in r.get("dense_bn_recal_draws", {}).items():
            dense.append(("bn_recal", int(stage.rsplit("_d", 1)[1]), e))
        for stage, draw, e in dense:
            rows.append({**base, "method": "dense", "sparsity": 0.0, "stage": stage, "bn_draw": draw,
                         "acc": four_region(e)})
        for method, m in r["methods"].items():
            for key, e in m["sparsities"].items():
                sp = float(key[1:])
                rows.append({**base, "method": method, "sparsity": sp, "stage": "one_shot", "bn_draw": None,
                             "acc": four_region(e["one_shot"])})
                if "bn_recal" in e:
                    rows.append({**base, "method": method, "sparsity": sp, "stage": "bn_recal", "bn_draw": draw0,
                                 "acc": four_region(e["bn_recal"])})
                for stage, de in e.get("bn_recal_draws", {}).items():
                    rows.append({**base, "method": method, "sparsity": sp, "stage": "bn_recal",
                                 "bn_draw": int(stage.rsplit("_d", 1)[1]), "acc": four_region(de)})
    df = pd.DataFrame(rows)
    if df.duplicated(["checkpoint_seed", "scoring_seed", "method", "sparsity", "stage", "bn_draw"]).any():
        raise ValueError("The same run appears twice")
    return df


def draw_table(df: pd.DataFrame, checkpoint_seed: int) -> pd.DataFrame:
    """Per method x sparsity: one-shot, first BN draw, mean over draws, within-seed SD and range across draws."""
    d = df[df.checkpoint_seed == checkpoint_seed]
    one = d[d.stage == "one_shot"].groupby(["method", "sparsity"]).acc.mean().rename("one_shot")
    bn = d[d.stage == "bn_recal"]
    first_draw = bn.bn_draw.min()
    first = bn[bn.bn_draw == first_draw].groupby(["method", "sparsity"]).acc.mean().rename("bn_first_draw")
    per_seed = bn.groupby(["method", "sparsity", "scoring_seed"]).acc
    out = pd.concat([one, first,
                     bn.groupby(["method", "sparsity"]).acc.mean().rename("bn_mean_all_draws"),
                     per_seed.std(ddof=1).groupby(["method", "sparsity"]).mean().rename("draw_sd_pp"),
                     (per_seed.max() - per_seed.min()).groupby(["method", "sparsity"]).max().rename("draw_range_max_pp"),
                     bn.groupby(["method", "sparsity"]).bn_draw.nunique().rename("draws")], axis=1)
    return out.reset_index()


def ranking_checks(df: pd.DataFrame, checkpoint_seed: int) -> pd.DataFrame:
    """In how many (scoring seed, BN draw) cells does each ordering hold after the refresh?"""
    bn = df[(df.checkpoint_seed == checkpoint_seed) & (df.stage == "bn_recal") & (df.method != "dense")]
    wide = bn.pivot_table(index=["sparsity", "scoring_seed", "bn_draw"], columns="method", values="acc")
    pruned = [m for m in ORDER if m in wide.columns]
    checks = {}
    if "magnitude" in wide:
        checks["Magnitude highest"] = wide[pruned].idxmax(axis=1) == "magnitude"
    if {"occ_taylor", "clean_taylor"} <= set(wide):
        checks["Occ-Taylor > Clean-Taylor"] = wide.occ_taylor > wide.clean_taylor
    if {"oagp_max", "oagp"} <= set(wide):
        checks["Condition-Max > OAGP"] = wide.oagp_max > wide.oagp
    for control in ("shuffled_taylor", "noise_taylor"):
        if {control, "clean_taylor"} <= set(wide):
            checks[f"{LABEL[control]} < Clean-Taylor"] = wide[control] < wide.clean_taylor
    rows = []
    for sp, block in wide.groupby(level="sparsity"):
        rows.append({"sparsity": sp, **{k: f"{int(v.loc[sp].sum())}/{len(v.loc[sp])}" for k, v in checks.items()}})
    return pd.DataFrame(rows)


def fmt(x, nd=2):
    return "" if pd.isna(x) else f"{x:.{nd}f}"


def markdown(df: pd.DataFrame) -> str:
    seeds = sorted(df.checkpoint_seed.unique())
    lines = ["# Repeated BN refreshes, random-image Taylor controls and a second training checkpoint", "",
             "LFW verification accuracy (%), equal-weight mean over the four held-out probe regions (eyes, "
             "mouth + nose, upper half, lower half). One-shot layerwise pruning of 19 non-stem convolutions; "
             "values are means over scoring seeds 42–44. A BN refresh re-estimates every BatchNorm mean and "
             "variance on 2,048 augmented CASIA training photos (forward passes only, weights fixed).", ""]
    for cs in seeds:
        t = draw_table(df, cs)
        draws = int(t.draws.max()) if t.draws.notna().any() else 0
        lines += [f"## Training checkpoint {cs}", "",
                  f"BN refresh repeated on {draws} independent photo draw(s). *Draw SD* is the sample SD across "
                  "draws within a scoring seed, averaged over scoring seeds; *max range* is the largest "
                  "max − min across draws in any scoring seed.", "",
                  "| Method | Sparsity | One-shot | BN (original draw) | BN (mean of draws) | Draw SD (pp) | Max range (pp) |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        t["o"] = t.method.map({m: i for i, m in enumerate(("dense",) + ORDER)})
        for _, r in t.sort_values(["o", "sparsity"]).iterrows():
            sp = "—" if r.sparsity == 0 else f"{int(round(r.sparsity * 100))}%"
            lines.append(f"| {LABEL[r.method]} | {sp} | {fmt(r.one_shot)} | {fmt(r.bn_first_draw)} | "
                         f"{fmt(r.bn_mean_all_draws)} | {fmt(r.draw_sd_pp)} | {fmt(r.draw_range_max_pp)} |")
        checks = ranking_checks(df, cs)
        if len(checks):
            lines += ["", "Orderings after the BN refresh, counted over scoring seeds × BN draws:", "",
                      "| Sparsity | " + " | ".join(checks.columns[1:]) + " |",
                      "|---:|" + "---:|" * (len(checks.columns) - 1)]
            for _, r in checks.iterrows():
                lines.append(f"| {int(round(r.sparsity * 100))}% | " + " | ".join(str(r[c]) for c in checks.columns[1:]) + " |")
        lines.append("")
    if len(seeds) > 1:
        lines += ["## Both training checkpoints (original BN draw)", "",
                  "| Method | Sparsity | " + " | ".join(f"One-shot {s} | BN {s}" for s in seeds) + " |",
                  "|---|---:|" + "---:|" * (2 * len(seeds))]
        tables = {s: draw_table(df, s).set_index(["method", "sparsity"]) for s in seeds}
        keys = sorted(set.intersection(*(set(t.index) for t in tables.values())),
                      key=lambda k: ((("dense",) + ORDER).index(k[0]), k[1]))
        for m, sp in keys:
            cells = " | ".join(f"{fmt(tables[s].loc[(m, sp), 'one_shot'])} | {fmt(tables[s].loc[(m, sp), 'bn_first_draw'])}"
                               for s in seeds)
            spl = "—" if sp == 0 else f"{int(round(sp * 100))}%"
            lines.append(f"| {LABEL[m]} | {spl} | {cells} |")
        lines.append("")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    df = long_table(a.runs)
    df.to_csv(out / "metrics_long.csv", index=False)
    pd.concat([draw_table(df, s).assign(checkpoint_seed=s) for s in sorted(df.checkpoint_seed.unique())]) \
        .to_csv(out / "summary.csv", index=False)
    (out / "summary.md").write_text(markdown(df), encoding="utf-8")
    print(f"Wrote {out / 'summary.md'}")


if __name__ == "__main__":
    main()
