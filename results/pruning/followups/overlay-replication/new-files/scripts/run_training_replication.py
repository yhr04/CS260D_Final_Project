"""Train Dense-Aug on a fresh training seed, leaving the original split and evaluation masks fixed."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from occprune.data import check_casia_split, load_casia, load_casia_split, train_indices_and_labels
from occprune.pipeline import run_dense
from occprune.protocol import file_sha256
from occprune.utils import load_config, resolve
from occprune.utils import get_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--training-seed", type=int, default=43)
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--amp", choices=("bf16", "none"), default="bf16")
    parser.add_argument("--workers", type=int, default=0)
    opts = parser.parse_args()
    cfg = load_config()
    cfg["seed"] = opts.training_seed
    dev = get_device(opts.device)
    cfg["data"].update(split_seed=42, cache_dir=str(Path(opts.cache_dir).resolve()), num_workers=opts.workers,
                       test_sets=["lfw"])
    cfg["train"].update(device=str(dev), amp=opts.amp, channels_last=dev.type != "mps", eval_batch_size=128, log_every=20)
    _, labels = load_casia(cfg["data"]["cache_dir"])
    split = load_casia_split(42)
    check_casia_split(split, labels)
    train, _, n_classes = train_indices_and_labels(labels, split["holdout_ids"])
    split_digest = file_sha256(resolve("results/splits/split_seed42.npz"))
    assert split_digest == "9f4057a3cd3aa2a8d466886e4a27d575e8b39dce659931c9bc9a3fb625474c95"
    assert len(train) == 481210 and n_classes == 10361 and len(split["holdout_ids"]) == 211
    print(json.dumps({"training_seed": opts.training_seed, "split_seed": 42, "split_sha256": split_digest,
                      "train_indices_sha256": hashlib.sha256(train.tobytes()).hexdigest(),
                      "train_images": len(train), "train_identities": n_classes,
                      "holdout_identities": len(split["holdout_ids"]), "validation_pairs": len(split["fold"]),
                      "validation_masks_sha256": file_sha256(resolve("results/masks/val_seed42_pair_occlusions.npz")),
                      "lfw_masks_sha256": file_sha256(resolve("results/masks/lfw_pair_occlusions.npz"))}), flush=True)
    run_dense("aug", cfg, opts.training_seed, resume=True, skip_if_exists=True)


if __name__ == "__main__":
    main()
