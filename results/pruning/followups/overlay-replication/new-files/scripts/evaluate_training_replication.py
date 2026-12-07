"""Evaluate both independently trained checkpoints at the same 50% layerwise sparsity."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np


REGIONS = ("eyes", "mouth_nose", "upper_half", "lower_half")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--reference-checkpoint", type=Path, required=True)
    parser.add_argument("--replicate-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    for scoring_seed in (42, 43, 44):
        fixed_inputs = None
        for training_seed, checkpoint in ((43, args.replicate_checkpoint), (42, args.reference_checkpoint)):
            run = output / f"training{training_seed}_scoring{scoring_seed}"
            if not (run / "result.json").exists():
                print(f"Starting training seed {training_seed}, scoring seed {scoring_seed}", flush=True)
                subprocess.run([
                    sys.executable, "-m", "occprune.prune_run", "--checkpoint", str(checkpoint.resolve()),
                    "--output", str(run), "--cache-dir", str(args.cache_dir.resolve()), "--device", args.device,
                    "--scoring-seed", str(scoring_seed), "--sparsity", "0.5", "--budget", "1024",
                    "--ft-epochs", "0", "--alpha", "0.5", "--test-set", "lfw",
                    "--no-save-banks", "--eval-batch-size", "128",
                ], check=True)
            r = json.loads((run / "result.json").read_text())
            assert r["checkpoint_metadata"]["seed"] == training_seed
            with checkpoint.open("rb") as f:
                assert r["checkpoint_sha256"] == hashlib.file_digest(f, "sha256").hexdigest()
            assert r["sparsities"] == [0.5] and r["scoring_seed"] == scoring_seed and len(r["methods"]) == 7
            assert r["budget"] == 1024 and r["fine_tuning"]["epochs"] == 0 and r["alpha"] == 0.5
            with np.load(run / "calibration.npz") as inputs:
                fixed = {k: v.copy() for k, v in inputs.items()}
            fixed["split_digest"] = r["split_sha256"]
            fixed.update(r["eval_mask_sha256"])
            if fixed_inputs is None:
                fixed_inputs = fixed
            else:
                assert fixed.keys() == fixed_inputs.keys()
                assert all(np.array_equal(val, fixed_inputs[k]) for k, val in fixed.items())
            entries = {"dense": r["dense"]}
            for method, data in r["methods"].items():
                [cell] = list(data["sparsities"].values())
                entries[method] = cell["one_shot"]
            for method, cell in entries.items():
                scores = {c: 100 * m["acc"] for c, m in cell["metrics"]["lfw"].items()}
                scores["four_region_mean"] = mean(scores[c] for c in REGIONS)
                results[training_seed, scoring_seed, method] = scores
    with (output / "per_seed.csv").open("w", newline="") as f:
        rows = [dict(training_seed=t, scoring_seed=s, method=m, **v) for (t, s, m), v in results.items()]
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = defaultdict(list)
    for (training_seed, scoring_seed, method), values in results.items():
        summary[training_seed, method].append(values["four_region_mean"])
    with (output / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("training_seed", "method", "four_region_mean_pct", "sd_across_scoring_seeds_pp"))
        writer.writerows((s, m, mean(vals), stdev(vals)) for (s, m), vals in summary.items())
    subprocess.run([sys.executable, str(Path(__file__).with_name("paired_training_seed_contrasts.py")),
                    str(output)], check=True)


if __name__ == "__main__":
    main()
