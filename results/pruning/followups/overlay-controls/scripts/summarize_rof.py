"""Summarize each model over pre-specified identity folds, then over scoring seeds."""
import argparse
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--require-complete", action="store_true", help="Require the full seven-method transfer analysis")
    args = parser.parse_args()
    methods = defaultdict(list)
    digest = None
    for filename in sorted((args.results / "models").glob("*.json")):
        raw = json.loads(filename.read_text())
        if digest and raw["pairs_sha256"] != digest:
            raise ValueError("Pair files differ between runs")
        digest = raw["pairs_sha256"]
        m = re.fullmatch(r"(.+?)_s(\d+)", raw["method"])
        variant, seed = (m.group(1),int(m.group(2))) if m else (raw["method"], None)
        methods[variant].append((seed, raw))
    if args.require_complete:
        expected = {"dense", "magnitude", "oagp", "condition_max", "clean_taylor", "occ_taylor", "pixel_shuffled_taylor"}
        if set(methods) != expected:
            raise ValueError(f"Missing or unexpected methods: {set(methods) ^ expected}")
        for method, entries in methods.items():
            expected_seeds = {None} if method in ("dense", "magnitude") else {42, 43, 44}
            if {seed for seed, _ in entries} != expected_seeds:
                raise ValueError(f"Incomplete {method}")
    rows = []
    for variant, entries in methods.items():
        seeds = sorted(k for k,_ in entries if k is not None)
        row = {"method":variant, "scoring_seeds":",".join(map(str,seeds)) if seeds else "deterministic"}
        for condition in ["neutral","masked","sunglasses"]:
            values = [100 * r["summary"][condition]["fold_mean"] for _,r in entries]
            row[condition + "_pct"] = round(statistics.mean(values), 4)
            row[condition + "_seed_sd_pp"] = round(statistics.stdev(values), 4) if len(values)>1 else ""
            # Range of the per-fold mean across scoring seeds, pooled nowhere across identities.
            byfold = defaultdict(list)
            for _,r in entries:
                for f in r["metrics"]:
                    if f["condition"] == condition:
                        byfold[f["fold"]].append(100 * f["accuracy"])
            fold_values = [statistics.mean(f) for f in byfold.values()]
            row[condition + "_fold_min_pct"] = round(min(fold_values),4)
            row[condition + "_fold_max_pct"] = round(max(fold_values),4)
        rows.append(row)
    with (args.results/"summary.csv").open("w", newline="") as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


if __name__ == "__main__":
    main()
