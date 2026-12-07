"""Paired LFW-pair bootstrap at fixed folds, fitted thresholds, and calibration seeds."""
import argparse
import csv
from pathlib import Path

import numpy as np

from occprune.faceverif import verification_metrics
from occprune.prune_run import sparsity_key


REGIONS = ("eyes", "mouth_nose", "upper_half", "lower_half")
CONTRASTS = (
    ("occ_taylor", "clean_taylor"),
    ("oagp_max", "oagp"),
    ("oagp_max", "occ_taylor"),
    ("magnitude", "oagp_max"),
)


def paired_intervals(run_dirs, draws=5000, seed=20261206):
    """Return mean differences (percentage points) and conditional percentile intervals."""
    methods = sorted(set(m for c in CONTRASTS for m in c))
    by_method = {m: [] for m in methods}
    labels = folds = None
    for run_dir in run_dirs:
        with np.load(Path(run_dir) / "pair_similarities.npz") as data:
            this_labels, this_folds = data["lfw/issame"], data["lfw/fold"]
            if labels is None:
                labels, folds = this_labels, this_folds
            else:
                assert np.array_equal(this_labels, labels) and np.array_equal(this_folds, folds)
            for method in methods:
                key = f"{method}/{sparsity_key(0.5)}/one_shot/lfw/"
                correct = [
                    verification_metrics(data[key + region], labels, folds)["correct"]
                    for region in REGIONS
                ]
                by_method[method].append(np.mean(correct, axis=0))
    assert len(labels) == 6000 and len(run_dirs) == 3
    # First average repeated views of the same pair across conditions and scoring
    # draws. Each bootstrap replicate samples 6,000 pair indices across the strata.
    correct_by_pair = {m: np.mean(rows, axis=0) for m, rows in by_method.items()}
    diffs = np.column_stack([correct_by_pair[a] - correct_by_pair[b] for a, b in CONTRASTS])
    rng = np.random.default_rng(seed)
    sums = np.zeros((draws, len(CONTRASTS)))
    for fold in np.unique(folds):
        for same in (False, True):
            group = np.flatnonzero((folds == fold) & (labels == same))
            assert len(group) == 300
            for start in range(0, draws, 128):
                count = min(128, draws - start)
                sampled = rng.choice(group, size=(count, len(group)), replace=True)
                sums[start:start + count] += diffs[sampled].sum(axis=1)
    point = diffs.mean(axis=0) * 100
    lower, upper = np.percentile(sums * (100 / len(labels)), (2.5, 97.5), axis=0)
    return [(a, b, point[i], lower[i], upper[i]) for i, (a, b) in enumerate(CONTRASTS)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="Directory with training42_scoring42 etc.")
    args = parser.parse_args()
    rows = []
    for training_seed in (42, 43):
        dirs = [args.root / f"training{training_seed}_scoring{s}" for s in (42, 43, 44)]
        rows += [(training_seed, *c) for c in paired_intervals(dirs)]
    with (args.root / "paired_contrasts.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("training_seed", "method", "reference", "mean_difference_pp", "lower_95_pp", "upper_95_pp"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
