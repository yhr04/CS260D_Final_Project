"""Verify matched prediction arrays and summarize a completed three-seed negative control."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


REGIONS = ("eyes", "mouth_nose", "upper_half", "lower_half")
METHODS = ("clean_taylor", "occ_taylor", "pixel_shuffled_taylor")
SEEDS = (42, 43, 44)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(base):
    summaries = []
    outcomes = {}
    mask_inputs = {}
    same_ref = fold_ref = None
    protocol = None
    for seed in SEEDS:
        for method in METHODS:
            path = base / f"seed{seed}" / method
            mask = json.loads((path / "mask.json").read_text())
            data = json.loads((path / "lfw/result.json").read_text())
            assert sha(path / "mask.npz") == mask["mask_sha256"] == data["mask_sha256"]
            assert sha(path / "lfw/pairs.npz") == data["pairs_sha256"]
            assert data["fine_tuning_steps"] == 0 and data["method"] == mask["method"] == method
            assert data["scoring_seed"] == mask["scoring_seed"] == seed and mask["budget"] == 1024
            assert mask["device"] == data["device"] and mask["sources"] == data["sources"]
            shared = (data["training_seed"], data["checkpoint_sha256"], data["device"], data["sources"],
                      data["lfw_sha256"], data["lfw_mask_sha256"], data["eval_kwargs"], mask["versions"])
            if protocol is None:
                protocol = shared
            else:
                assert protocol == shared
            assert mask["prunable_nonzero"] == 5578752 and mask["sparsity"] == .5
            keys = ("calibration_metadata", "image_array", "original_indices", "training_labels", "all_square_boxes")
            checks = [mask["inputs"][key] for key in keys]
            if seed in mask_inputs:
                assert checks == mask_inputs[seed]
            else:
                mask_inputs[seed] = checks
            with np.load(path / "lfw/pairs.npz", allow_pickle=False) as pairs:
                same, fold = pairs["issame"], pairs["fold"]
                if same_ref is None:
                    same_ref, fold_ref = same.copy(), fold.copy()
                np.testing.assert_array_equal(same, same_ref)
                np.testing.assert_array_equal(fold, fold_ref)
                assert same.shape == (6000,) and len(np.unique(fold)) == 10 and same.sum() == 3000
                result = {key: pairs[f"correct/{key}"].astype(float) for key in ("clean", *REGIONS)}
                for key, arr in result.items():
                    thresholds = np.asarray(data["metrics"][key]["thresholds"])
                    sims = pairs[f"similarities/{key}"].astype(np.float64)
                    np.testing.assert_array_equal((sims > thresholds[fold]) == same, arr)
                    np.testing.assert_allclose(data["metrics"][key]["acc"], arr.mean(), atol=1e-14)
            outcomes[(seed, method)] = np.mean([result[r] for r in REGIONS], axis=0)
            accuracy = 100 * outcomes[(seed, method)].mean()
            np.testing.assert_allclose(accuracy, data["region_mean"] * 100, atol=1e-12)
            summaries.append(dict(seed=seed, method=method, clean=100 * result["clean"].mean(),
                                  **{k: 100 * result[k].mean() for k in REGIONS},
                                  four_region_mean=accuracy, score_seconds=mask["scoring_seconds"],
                                  evaluation_seconds=data["evaluation_seconds"]))
    with (base / "per_seed.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summaries[0]))
        w.writeheader()
        w.writerows(summaries)
    overlaps = {}
    bit_counts = np.array([k.bit_count() for k in range(256)], dtype=np.uint8)
    for left, right in ((METHODS[0], METHODS[1]), (METHODS[2], METHODS[0]), (METHODS[2], METHODS[1])):
        per_seed = []
        for seed in SEEDS:
            directory = base / f"seed{seed}"
            with np.load(directory / left / "mask.npz") as a, np.load(directory / right / "mask.npz") as b:
                assert set(a.files) == set(b.files)
                intersect = sum(int(bit_counts[a[k] & b[k]].sum()) for k in a.files)
                union = sum(int(bit_counts[a[k] | b[k]].sum()) for k in a.files)
            per_seed.append(intersect / union)
        overlaps[f"{left}_vs_{right}"] = {"per_seed": per_seed, "mean": np.mean(per_seed)}
    aggregate = {}
    for method in METHODS:
        rows = [row for row in summaries if row["method"] == method]
        aggregate[method] = {}
        for key in ("clean", *REGIONS, "four_region_mean"):
            vals = [row[key] for row in rows]
            aggregate[method][key] = {"mean_percent": np.mean(vals), "sd_across_seeds_pp": np.std(vals, ddof=1)}
    # Paired resampling stratified by fold and class, keeping conditions and scoring seeds linked
    # within an LFW pair. Thresholds remain the original nine-fold-calibrated thresholds.
    folds = np.unique(fold_ref)
    pools = [np.flatnonzero((fold_ref == f) & (same_ref == label)) for f in folds for label in (True, False)]
    deltas = {}
    for other in METHODS[:2]:
        pair_diffs = np.stack([outcomes[s, METHODS[2]] - outcomes[s, other] for s in SEEDS])
        avg_pair = pair_diffs.mean(axis=0)
        rng = np.random.default_rng(26042)
        n_draws = 2000
        counts = np.zeros(n_draws)
        for pool in pools:
            draws = rng.choice(pool, size=(n_draws, len(pool)), replace=True)
            counts += avg_pair[draws].sum(axis=1)
        draws_pp = 100 * counts / len(avg_pair)
        deltas[f"pixel_shuffled_taylor_minus_{other}"] = {
            "mean_pp": 100 * avg_pair.mean(), "per_seed_pp": (100 * pair_diffs.mean(axis=1)).tolist(),
            "conditional_paired_percentile_ci95_pp": np.quantile(draws_pp, [.025, .975]).tolist()
        }
    report = {"accuracy": aggregate, "four_region_deltas": deltas, "kept_coordinate_jaccard": overlaps,
              "bootstrap": "2000 pair-level, stratified by fold and match label; seeds and mask regions stay paired, thresholds fixed."}
    (base / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    labels = {"clean_taylor": "Clean-Taylor", "occ_taylor": "Occ-Taylor",
              "pixel_shuffled_taylor": "Pixel-Shuffled Taylor"}
    md = ["# LFW verification after one-shot pruning at 50% sparsity", "",
          "Entries give the mean accuracy (%) and sample standard deviation in percentage points over "
          "three scoring seeds (42, 43, 44). All scoring and evaluation used a single training-seed-42 checkpoint on MPS.", "",
          "| Scoring method | Clean probe | Eyes | Mouth + nose | Upper half | Lower half | Four-region mean |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        acc = aggregate[method]
        cells = [f"{acc[k]['mean_percent']:.2f} ± {acc[k]['sd_across_seeds_pp']:.2f}"
                 for k in ("clean", *REGIONS, "four_region_mean")]
        md.append("| " + " | ".join([labels[method], *cells]) + " |")
    md.extend(["", "Paired differences in the four-region mean (percentage points)", "",
               "| Comparison | Pixel-Shuffled minus comparator | Conditional 95% CI |",
               "|---|---:|---:|"])
    for other in METHODS[:2]:
        record = deltas[f"pixel_shuffled_taylor_minus_{other}"]
        lo, hi = record["conditional_paired_percentile_ci95_pp"]
        md.append(f"| Pixel-Shuffled vs {labels[other]} | {record['mean_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
    md.extend(["", "CIs use 2,000 paired LFW bootstrap draws, stratified by fold and match label. "
               "Folds, thresholds, scoring draws and the training checkpoint are fixed.", "",
               "Retained-weight set Jaccard similarity averaged over scoring draws", "",
               "| Pair of rankings | Mean pooled Jaccard |", "|---|---:|"])
    for left, right in ((METHODS[0], METHODS[1]), (METHODS[2], METHODS[0]), (METHODS[2], METHODS[1])):
        metric = overlaps[f"{left}_vs_{right}"]["mean"]
        md.append(f"| {labels[left]} / {labels[right]} | {metric:.3f} |")
    (base / "summary.md").write_text("\n".join(md) + "\n")
    for m, row in aggregate.items():
        print(m, row["four_region_mean"])
    print(deltas)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    summarize(parser.parse_args().directory)
