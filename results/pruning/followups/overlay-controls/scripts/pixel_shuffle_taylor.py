"""Matched pixel-shuffled, clean and square-occluded per-example Taylor controls on LFW."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from occprune.faceverif import dataset_seed, embed_kwargs, evaluate_pairs, pair_conditions
from occprune.occlusion import sample_train_boxes
from occprune.pipeline import load_checkpoint
from occprune.protocol import array_sha256, file_sha256, load_fixed_conditions, scoring_views
from occprune.pruning import apply_masks_, layerwise_masks, mean_banks, prunable_layers, taylor_scores
from occprune.utils import Timer, env_info, get_device, set_seed

REPO = Path(__file__).resolve().parents[1]
CHECKPOINT = "d8248b5dda150101f1b80188ad58d5b9b23977abd1843e58657f0cd5ef001bc3"
LFW = "3bcc706250d5e5f509cacad55d075f3b02d1e86040a1da9f5985e91d21cccabb"
METHODS = ("clean_taylor", "occ_taylor", "pixel_shuffled_taylor")
REGIONS = ("eyes", "mouth_nose", "upper_half", "lower_half")
# Recorded before this follow-up by the original seed42 workflow.
CAL_SHA = {
    42: ("f5b2ecba8e5d6accda5dbf61383f3e893167604a2d2fffe736ca056240b707dd", "a06a0af89905f3926b7d74fd166759096f2510233796e0ea93683cd3809b14c6"),
    43: ("6bb382c0cb80c4e09ee66b859a6639b65ee75eef5c508f78ff20194a9b734566", "2a53e770637018c95d93b24c3babeb120f96a78c4ffd16be10fdd0ebdc078fbd"),
    44: ("ee0148a9025d3b3cf0658a49b8b615dd6c0b90458a91e4f319a3a89372feda2b", "23d915089eec5b67e4e98e78baea321b8c3cfc28fc20a49d9a14db70fc8fb912"),
}


def checked(path, expected):
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f"Input digest mismatch: {path}")
    return actual


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def shuffle_pixels(images, seed, original_indices):
    """Preserve each image's RGB triples exactly; destroy position using a separate per-photo stream."""
    shuffled = np.empty_like(images)
    for j, original in enumerate(original_indices):
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([504958, seed, int(original)])))
        pixels = images[j].reshape(-1, 3)
        shuffled[j] = pixels[rng.permutation(len(pixels))].reshape(images[j].shape)
    return shuffled


def get_calibration(args, seed, cfg):
    folder = args.data / ("casia" if seed == 42 else f"scoring_seed{seed}")
    meta_path, imgs_path = folder / "calibration.npz", folder / "calibration_images.npy"
    meta_hash, imgs_hash = CAL_SHA[seed]
    checked(meta_path, meta_hash)
    checked(imgs_path, imgs_hash)
    with np.load(meta_path, allow_pickle=False) as src:
        original = np.concatenate((src["clean_indices"], src["occluded_indices"]))
        labels, boxes_b = src["targets"], src["boxes"]
    images = np.load(imgs_path, allow_pickle=False)
    if len(np.unique(original)) != 1024 or images.shape != (1024, 112, 112, 3) or images.dtype != np.uint8:
        raise ValueError("Unexpected compact calibration inputs")
    # Matches occprune.protocol.calibration_draw. Half B retains the original published boxes.
    ratio = tuple(cfg["occlusion"]["train_ratio"])
    boxes_a = sample_train_boxes(512, 1.0, ratio, 112, 112, np.random.default_rng([seed, 1]))
    return images, labels, original, np.concatenate((boxes_a, boxes_b)), {
        "calibration_metadata": meta_hash, "image_array": imgs_hash,
        "original_indices": array_sha256(original), "training_labels": array_sha256(labels),
        "all_square_boxes": array_sha256(np.concatenate((boxes_a, boxes_b))),
    }


def produce_mask(args, device, seed, method, sources):
    dest = args.out / f"seed{seed}" / method
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_dir():
        receipt = json.loads((dest / "mask.json").read_text())
        if receipt["method"] != method or receipt["scoring_seed"] != seed or receipt["sources"] != sources:
            raise ValueError(f"Stale mask receipt: {dest}")
        checked(dest / "mask.npz", receipt["mask_sha256"])
        return
    model, head, meta = load_checkpoint(args.checkpoint, device, weights_only=True)
    if (meta["seed"], meta["mode"], meta["epoch"], meta["n_classes"]) != (42, "aug", 20, 10361):
        raise ValueError("Unexpected checkpoint metadata")
    model = model.to(memory_format=torch.contiguous_format).eval()
    head.eval()
    cfg = meta["config"]
    images, labels, original, rects, hashes = get_calibration(args, seed, cfg)
    if method == "pixel_shuffled_taylor":
        images = shuffle_pixels(images, seed, original)
        hashes["shuffled_images"] = array_sha256(images)
    with Timer(device) as timer:
        banks = []
        for start in (0, 512):
            idx = np.arange(start, start + 512)
            boxes = rects[idx] if method == "occ_taylor" else None
            batches = scoring_views(images, labels, idx, boxes, cfg["occlusion"]["fill"], device)
            banks.append(taylor_scores(model, head, batches))
            print(f"scored seed={seed} {method}: {start+512}/1024", flush=True)
        masks = layerwise_masks(mean_banks(*banks), 0.5)
    if len(masks) != 19 or any(int(v.sum()) * 2 != v.numel() for v in masks.values()):
        raise ValueError("Unexpected layerwise mask sparsity")
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "completed"
        stage.mkdir()
        np.savez_compressed(stage / "mask.npz", **{k: np.packbits(v.numpy()) for k, v in masks.items()})
        receipt = dict(training_seed=42, scoring_seed=seed, method=method, budget=1024, sparsity=0.5,
                       checkpoint_sha256=CHECKPOINT, inputs=hashes, device=str(device), sources=sources,
                       mask_sha256=file_sha256(stage / "mask.npz"), backward_examples=1024,
                       prunable_nonzero=sum(int(m.sum()) for m in masks.values()), scoring_seconds=timer.elapsed,
                       versions=env_info())
        write_json(stage / "mask.json", receipt)
        stage.rename(dest)
    print(f"mask ready: {dest} ({timer.elapsed:.1f}s)", flush=True)


def get_lfw(args, cfg):
    path = args.data / "lfw/pairs_lfw.npz"
    checked(path, LFW)
    with np.load(path, allow_pickle=False) as src:
        images, same = src["images"], src["issame"]
    with np.load(REPO / "results/dense/dense_aug_seed42_pair_sims.npz", allow_pickle=False) as ref:
        np.testing.assert_array_equal(same, ref["lfw/issame"])
    pairs, folds = np.arange(12000).reshape(-1, 2), np.repeat(np.arange(10), 600)
    oc = cfg["occlusion"]
    mask_file = REPO / "results/masks/lfw_pair_occlusions.npz"
    expected = pair_conditions(6000, oc["test_ratios"], oc["test_regions"], dataset_seed(oc["test_seed"], "lfw"))
    conds = load_fixed_conditions(mask_file, expected)
    selected = {key: conds[key] for key in ("clean", *REGIONS)}
    return images, pairs, same, folds, selected, file_sha256(mask_file)


def evaluate(args, device, seed, method, bench, cfg, sources):
    dest = args.out / f"seed{seed}" / method
    receipt = json.loads((dest / "mask.json").read_text())
    checked(dest / "mask.npz", receipt["mask_sha256"])
    eval_dir = dest / "lfw"
    images, pairs, same, folds, conds, boxes_hash = bench
    if eval_dir.is_dir():
        old = json.loads((eval_dir / "result.json").read_text())
        if (old["sources"] != sources or old["mask_sha256"] != receipt["mask_sha256"]
                or old["eval_batch_size"] != args.batch or old["device"] != str(device)):
            raise ValueError(f"Stale evaluation: {eval_dir}")
        return
    model, _, _ = load_checkpoint(args.checkpoint, device, weights_only=True)
    with np.load(dest / "mask.npz", allow_pickle=False) as src:
        masks = {k: torch.from_numpy(np.unpackbits(src[k], count=l.weight.numel()).reshape(l.weight.shape).astype(bool))
                 for k, l in prunable_layers(model).items()}
    apply_masks_(model, masks)
    kwargs = embed_kwargs(cfg, device)
    kwargs["batch_size"] = args.batch
    with Timer(device) as timer:
        scores = evaluate_pairs(model, images, pairs, same, conds, folds, **kwargs)
    sims = scores.pop("_sims")
    if any(v.shape != (6000,) or not np.isfinite(v).all() for v in sims.values()):
        raise ValueError("Invalid LFW similarities")
    correct = {key: value.pop("correct") for key, value in scores.items()}
    with TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp) / "lfw"
        stage.mkdir()
        np.savez_compressed(stage / "pairs.npz", issame=same, fold=folds,
                            **{f"similarities/{k}": v for k, v in sims.items()},
                            **{f"correct/{k}": v for k, v in correct.items()})
        result = dict(training_seed=42, scoring_seed=seed, method=method, device=str(device), sources=sources,
                      checkpoint_sha256=CHECKPOINT, mask_sha256=receipt["mask_sha256"], lfw_sha256=LFW,
                      lfw_mask_sha256=boxes_hash, pairs_sha256=file_sha256(stage / "pairs.npz"),
                      eval_batch_size=args.batch, eval_kwargs={k: str(v) for k, v in kwargs.items()},
                      evaluation_seconds=timer.elapsed, fine_tuning_steps=0, metrics=scores,
                      region_mean=float(np.mean([scores[k]["acc"] for k in REGIONS])))
        write_json(stage / "result.json", result)
        stage.rename(eval_dir)
    print(f"evaluated seed={seed} {method} four-region mean={result['region_mean']:.6f} ({timer.elapsed:.1f}s)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Original compact official_seed42 data directory.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=REPO / "results/pixel_shuffle")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seeds", nargs="+", type=int, choices=(42, 43, 44), default=[42, 43, 44])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--action", choices=("masks", "evaluate", "both"), default="both")
    args = parser.parse_args()
    args.checkpoint = args.checkpoint.resolve()
    checked(args.checkpoint, CHECKPOINT)
    device = get_device(args.device)
    set_seed(42)
    torch.set_num_threads(3)
    sources = {"runner": file_sha256(Path(__file__))}
    for f in ("pruning", "protocol", "pipeline", "faceverif", "transforms", "occlusion", "utils"):
        sources[f] = file_sha256(REPO / f"src/occprune/{f}.py")
    if args.action in ("masks", "both"):
        for seed in args.seeds:
            for method in args.methods:
                produce_mask(args, device, seed, method, sources)
    if args.action in ("evaluate", "both"):
        _, _, meta = load_checkpoint(args.checkpoint, device, weights_only=True)
        cfg = meta["config"]
        bench = get_lfw(args, cfg)
        for seed in args.seeds:
            for method in args.methods:
                evaluate(args, device, seed, method, bench, cfg, sources)


if __name__ == "__main__":
    main()
