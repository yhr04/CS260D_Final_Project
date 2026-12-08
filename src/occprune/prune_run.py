"""One-shot pruning comparison on one Dense-Aug verification checkpoint.

Every method starts from the same checkpoint, uses the same calibration originals and the same
evaluation pairs / fixed occlusions, and is pruned layerwise (unstructured, equal sparsity per layer).

Methods (scoring data per method; B = budget):
    random        uniform random scores (seeded by the scoring seed)        0 backward passes
    magnitude     |w|                                                        0
    clean_taylor  per-image Taylor on B clean views                          B
    occ_taylor    per-image Taylor on B occluded views                       B
    mixed_taylor  per-image Taylor on B/2 clean + B/2 occluded views         B
    oagp          per-layer normalised clean / occluded banks, weighted mean B (same views as mixed)
    oagp_max      per-layer normalised clean / occluded banks, coordinatewise max

Calibration: B originals drawn from the training identities, split into halves A and B.
Four banks of per-image Taylor scores are computed once and shared:
    clean_A, clean_B, occ_A, occ_B   (occluded views use random squares, area ~ U(train_ratio)).
clean_taylor = mean(clean_A, clean_B), occ_taylor = mean(occ_A, occ_B),
mixed_taylor = mean(clean_A, occ_B); oagp / oagp_max combine clean_A and occ_B.
Mixed, OAGP and OAGP-max therefore see exactly the same 1024 views; they differ only in how the
two conditions are combined. Halves A-clean / B-occluded are the draws of the first team run.

Optional control methods (not run by default) score the same originals as clean_taylor after
destroying their face structure, keeping each photo's colours and identity label:
    shuffled_taylor  pixel positions permuted independently within each photo                B
    noise_taylor     Gaussian pixels with each photo's own per-channel mean and std             B

Optional BN recalibration (`bn_recal_images` > 0): after the one-shot evaluation, a copy of each
pruned model gets its BatchNorm running statistics re-estimated on N training images (forward passes
only, no weight update) and is evaluated again as stage "bn_recal". The same N images (Dense-Aug
augmentation, seeded by the checkpoint seed) are used for every method, sparsity and scoring seed.
With `bn_recal_draws` = D > 1 the refresh is repeated on D - 1 further independent draws of N images
(seeds checkpoint seed + 1000 k); each extra draw is stage "bn_recal_d<seed>" under "bn_recal_draws".

Results land in a NEW output directory: result.json, calibration.npz, pair_similarities.npz and,
unless disabled, masks.npz and condition_scores.npz (large, git-ignored).
"""
from __future__ import annotations

import argparse
import copy
import tempfile
from pathlib import Path

import numpy as np
import torch

from .data import casia_split_path, check_casia_split, load_casia, load_pairs, train_indices_and_labels
from .faceverif import dataset_seed, drop_per_pair, embed_kwargs, evaluate_pairs, pair_conditions
from .occlusion import sample_train_boxes
from .pipeline import load_checkpoint
from .protocol import (
    calibration_draw, file_sha256, load_fixed_conditions, parameter_counts, scoring_views,
    verify_checkpoint_split,
)
from .pruning import (
    apply_masks_, condition_scores, enforce_masks_, layerwise_masks, magnitude_scores,
    mean_banks, random_scores, taylor_scores,
)
from .transforms import preprocess, to_tensor_images
from .training import amp_dtype, epoch_batches, lr_lambda, make_loader, param_groups, train_step
from .utils import Timer, env_info, get_device, load_config, resolve, save_json, set_seed

METHODS = ("random", "magnitude", "clean_taylor", "occ_taylor", "mixed_taylor", "oagp", "oagp_max")
CONTROL_METHODS = ("shuffled_taylor", "noise_taylor")
ALL_METHODS = METHODS + CONTROL_METHODS
METHOD_LABEL = {"random": "Random", "magnitude": "Magnitude", "clean_taylor": "Clean-Taylor",
                "occ_taylor": "Occ-Taylor", "mixed_taylor": "Mixed-Taylor", "oagp": "OAGP", "oagp_max": "OAGP-max",
                "shuffled_taylor": "Shuffled-Taylor", "noise_taylor": "Noise-Taylor"}
BANKS_USED = {"random": (), "magnitude": (), "clean_taylor": ("clean_A", "clean_B"),
              "occ_taylor": ("occ_A", "occ_B"), "mixed_taylor": ("clean_A", "occ_B"),
              "oagp": ("clean_A", "occ_B"), "oagp_max": ("clean_A", "occ_B"),
              "shuffled_taylor": ("shuf_A", "shuf_B"), "noise_taylor": ("noise_A", "noise_B")}
BANK_ORDER = ("clean_A", "occ_B", "clean_B", "occ_A", "shuf_A", "shuf_B", "noise_A", "noise_B")
RANDOMIZED_STREAM = {"shuffled": 21, "noise": 22}


def sparsity_key(s: float) -> str:
    return f"s{float(s):g}"


def randomized_images(images, indices, kind, scoring_seed) -> np.ndarray:
    """uint8 copies of `images[indices]` that keep each photo's colours but lose its face structure.

    shuffled: one independent permutation of the pixel positions per photo (RGB triples move together).
    noise: i.i.d. Gaussian pixels with the photo's own per-channel mean and std, rounded and clipped to 0-255.
    Each photo's stream depends only on (scoring seed, kind, original row index).
    """
    out = np.empty((len(indices), *images.shape[1:]), dtype=np.uint8)
    for k, i in enumerate(indices):
        flat = np.asarray(images[i]).reshape(-1, images.shape[-1])
        rng = np.random.default_rng([scoring_seed, RANDOMIZED_STREAM[kind], int(i)])
        if kind == "shuffled":
            new = flat[rng.permutation(len(flat))]
        else:
            x = flat.astype(np.float64)
            new = np.clip(np.rint(rng.standard_normal(x.shape) * x.std(0) + x.mean(0)), 0, 255).astype(np.uint8)
        out[k] = new.reshape(images.shape[1:])
    return out


def bn_draw_seeds(seed: int, draws: int) -> list[int]:
    """Draw 0 reuses the checkpoint seed (the original refresh); extra draws use seed + 1000 k."""
    return [seed + 1000 * k for k in range(draws)]


def _method_scores(method, model, banks, alpha, scoring_seed):
    if method == "random":
        return random_scores(model, scoring_seed)
    if method == "magnitude":
        return magnitude_scores(model)
    if method in ("clean_taylor", "occ_taylor", "mixed_taylor", *CONTROL_METHODS):
        return mean_banks(*(banks[b] for b in BANKS_USED[method]))
    agg = "alpha_weighted" if method == "oagp" else "condition_max"
    return condition_scores(banks["clean_A"], banks["occ_B"], method=agg, alpha=alpha)


def _fine_tune(model, head, masks, labels, train_idx, cfg, seed, epochs, lr, warmup_steps, dev):
    """Augmented fine-tuning (Dense-Aug recipe: random squares w.p. train_prob, flips) with its own
    learning rate: linear warm-up for `warmup_steps`, then cosine from `lr` to 0. Masks are
    re-applied after every optimizer step. Batches and boxes depend only on `seed`, so every
    method sees the same fine-tuning data."""
    t, occ = cfg["train"], cfg["occlusion"]
    bs = t["batch_size"]
    steps = len(train_idx) // bs
    if not steps or bs < 2:
        raise ValueError("Fine-tuning requires a complete batch of at least two training images")
    set_seed(seed, t["deterministic"])
    g = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng([seed, 7])
    opt = torch.optim.SGD(param_groups(model, head, t["weight_decay"]), lr=lr, momentum=t["momentum"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(epochs * steps, warmup_steps))
    model.train()
    head.train()
    lrs = []
    with Timer(dev) as timer:
        for _ in range(epochs):
            batches = epoch_batches(train_idx, bs, g)
            for idx, xb in zip(batches, make_loader(cfg, batches, pin_memory=dev.type == "cuda")):
                boxes = sample_train_boxes(bs, occ["train_prob"], tuple(occ["train_ratio"]), 112, 112, rng)
                flip = torch.rand(bs, generator=g) < 0.5 if t["hflip"] else None
                x8 = xb.to(dev, non_blocking=True).permute(0, 3, 1, 2)
                y = torch.as_tensor(labels[idx], device=dev)
                lrs.append(opt.param_groups[0]["lr"])
                loss, _ = train_step(model, head, opt, sched, x8, y, boxes, flip, cfg)
                enforce_masks_(model, masks)
                if not torch.isfinite(loss).item():
                    raise FloatingPointError("Non-finite fine-tuning loss")
    model.eval()
    head.eval()
    return {"steps": steps * epochs, "examples": steps * epochs * bs, "seconds": timer.elapsed,
            "lr": lr, "warmup_steps": warmup_steps, "lr_first": lrs[0], "lr_max": max(lrs), "lr_last": lrs[-1]}


def bn_recal_indices(train_idx: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Sorted training rows used to re-estimate BatchNorm statistics (independent of the scoring seed)."""
    if not 0 < n <= len(train_idx):
        raise ValueError("bn_recal_images must be between 1 and the number of training images")
    return np.sort(np.random.default_rng([seed, 11]).choice(train_idx, n, replace=False))


@torch.no_grad()
def recalibrate_bn_(model, images, idx, cfg, seed, dev) -> dict:
    """Re-estimate every BatchNorm's running mean / variance in place: reset them, then forward `idx`
    in train mode with momentum=None (exact average over batches). Weights are not touched, so
    pruned weights stay zero. Inputs follow the Dense-Aug training distribution (squares w.p.
    train_prob, flips) and the training autocast / memory format, i.e. how the dense statistics arose."""
    t, occ = cfg["train"], cfg["occlusion"]
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    if not bns:
        raise ValueError("Model has no BatchNorm layers")
    saved = [(m, m.momentum) for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    rng = np.random.default_rng([seed, 12])
    g = torch.Generator().manual_seed(seed)
    dt = amp_dtype(t["amp"])
    bs = t["batch_size"]
    was_training = model.training
    model.train()
    with Timer(dev) as timer:
        for s in range(0, len(idx), bs):
            rows = idx[s:s + bs]
            x8 = to_tensor_images(images[rows], dev)
            boxes = sample_train_boxes(len(rows), occ["train_prob"], tuple(occ["train_ratio"]), 112, 112, rng)
            flip = torch.rand(len(rows), generator=g) < 0.5 if t["hflip"] else None
            x = preprocess(x8, boxes, occ["fill"], flip)
            if t["channels_last"]:
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device_type=x.device.type, dtype=dt, enabled=dt is not None):
                model(x)
    for m, momentum in saved:
        m.momentum = momentum
    model.train(was_training)
    return {"images": int(len(idx)), "batches": -(-len(idx) // bs), "bn_layers": len(bns), "seconds": timer.elapsed}


def run_pruning(checkpoint, output, *, methods=METHODS, sparsities=(0.5,), cache_dir=None, split_path=None,
                masks_dir="results/masks", data_label="CASIA-WebFace", alpha=None, budget=None,
                scoring_seed=42, ft_epochs=None, ft_lr=None, ft_warmup_steps=None, device="auto",
                eval_batch_size=None, test_sets=(), save_banks=True, save_masks=True, bn_recal_images=None,
                bn_recal_draws=1):
    """Run every (method, sparsity) on validation (+ `test_sets` once settings are fixed).

    Defaults for alpha / budget / ft_* come from the `prune` section of configs/default.yaml.
    Scores are computed once per method and reused for every sparsity.
    """
    pcfg = load_config().get("prune", {})
    alpha = pcfg.get("alpha", 0.5) if alpha is None else alpha
    budget = pcfg.get("budget", 1024) if budget is None else budget
    ft_epochs = pcfg.get("ft_epochs", 0) if ft_epochs is None else ft_epochs
    ft_lr = pcfg.get("ft_lr", 0.01) if ft_lr is None else ft_lr
    ft_warmup_steps = pcfg.get("ft_warmup_steps", 0) if ft_warmup_steps is None else ft_warmup_steps
    bn_recal_images = pcfg.get("bn_recal_images", 0) if bn_recal_images is None else bn_recal_images
    methods = tuple(methods)
    sparsities = tuple(float(s) for s in sparsities)
    out, checkpoint = resolve(output), resolve(checkpoint)
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Selected Dense-Aug checkpoint with model + CosFace head required: {checkpoint}")
    if not methods or set(methods) - set(ALL_METHODS) or len(set(methods)) != len(methods):
        raise ValueError(f"methods must be distinct names from {ALL_METHODS}")
    if bn_recal_draws < 1 or (bn_recal_draws > 1 and not bn_recal_images):
        raise ValueError("bn_recal_draws must be at least 1, and extra draws need bn_recal_images > 0")
    if not sparsities or any(not 0 <= s <= 1 for s in sparsities):
        raise ValueError("sparsities must lie in [0,1]")
    if not 0 <= alpha <= 1 or ft_epochs < 0 or ft_lr <= 0 or ft_warmup_steps < 0 or bn_recal_images < 0:
        raise ValueError("α must be in [0,1]; ft_epochs / ft_warmup_steps / bn_recal_images nonnegative; "
                         "ft_lr positive")
    dev = get_device(device)
    dense, dense_head, meta = load_checkpoint(checkpoint, dev, weights_only=True)
    if meta["mode"] != "aug":
        raise ValueError("The pruning comparison requires the selected Dense-Aug checkpoint")
    cfg, seed = copy.deepcopy(meta["config"]), int(meta["seed"])
    split_seed = int(meta.get("split_seed", seed))   # training-seed replications keep the seed-42 identity split
    set_seed(seed, cfg["train"]["deterministic"])
    if eval_batch_size is not None:
        if eval_batch_size < 1:
            raise ValueError("eval_batch_size must be positive")
        cfg["train"]["eval_batch_size"] = eval_batch_size
    if not set(test_sets).issubset(cfg["data"]["test_sets"]):
        raise ValueError("Unrecognised test set")
    cache = resolve(cache_dir or cfg["data"]["cache_dir"])
    cfg["data"]["cache_dir"] = str(cache)          # fine-tuning DataLoader reads the same cache
    split_path = resolve(split_path or casia_split_path(split_seed))
    images, labels = load_casia(cache)
    if len(labels) != len(images) or images.shape[1:] != (112, 112, 3) or images.dtype != np.uint8:
        raise ValueError("Expected aligned uint8 images and matching labels")
    split, split_hash = verify_checkpoint_split(split_path, meta)
    check_casia_split(split, labels)
    train_idx, remapped, n_cls = train_indices_and_labels(labels, split["holdout_ids"])
    if n_cls != meta["n_classes"]:
        raise ValueError("Training label remapping does not match the CosFace checkpoint")
    occ = cfg["occlusion"]
    bn_seeds = bn_draw_seeds(seed, bn_recal_draws) if bn_recal_images else []
    recal_idx = {s: bn_recal_indices(train_idx, bn_recal_images, s) for s in bn_seeds}

    def bn_stage(s):
        return "bn_recal" if s == seed else f"bn_recal_d{s}"
    first, second, boxes_first, boxes_second = calibration_draw(train_idx, budget, scoring_seed, occ["train_ratio"])
    val_pairs, val_same, val_fold = split["val_pairs"], split["val_issame"], split["fold"]
    if len(np.unique(val_fold)) < 2:
        raise ValueError("Validation requires multiple held-out folds")
    mask_dir = resolve(masks_dir)
    val_expected = pair_conditions(len(val_pairs), occ["val_ratios"], [], dataset_seed(occ["val_seed"], f"casia{split_seed}"))
    val_mask_path = mask_dir / f"val_seed{split_seed}_pair_occlusions.npz"
    inputs = {"validation": (images, val_pairs, val_same, val_fold, load_fixed_conditions(val_mask_path, val_expected))}
    mask_hashes = {"validation": file_sha256(val_mask_path)}
    for name in test_sets:
        test = load_pairs(cache, name)
        same = test["issame"]
        pairs = np.arange(len(same) * 2).reshape(-1, 2)
        expected = pair_conditions(len(same), occ["test_ratios"], occ["test_regions"], dataset_seed(occ["test_seed"], name))
        path = mask_dir / f"{name}_pair_occlusions.npz"
        folds = np.arange(len(same)) * 10 // len(same)
        inputs[name] = (test["images"], pairs, same, folds, load_fixed_conditions(path, expected))
        mask_hashes[name] = file_sha256(path)

    result = {
        "data_label": data_label, "checkpoint": checkpoint.name, "checkpoint_sha256": file_sha256(checkpoint),
        "checkpoint_metadata": meta, "config": cfg, "device": str(dev), "environment": env_info(),
        "split_seed": split_seed, "split_sha256": split_hash, "eval_mask_sha256": mask_hashes,
        "n_train_images": len(train_idx), "n_train_classes": n_cls,
        "scoring_seed": scoring_seed, "fine_tuning_seed": seed,
        "methods_run": list(methods), "sparsities": list(sparsities), "alpha": alpha, "budget": budget,
        "fine_tuning": {"epochs": ft_epochs, "lr": ft_lr, "warmup_steps": ft_warmup_steps,
                        "schedule": "linear warm-up then per-step cosine to 0; masks re-applied after every step"},
        "bn_recalibration": {"images": int(bn_recal_images), "seed": seed, "draw_seeds": bn_seeds,
                             "procedure": "reset running stats, cumulative average over Dense-Aug-augmented "
                                          "training views in train mode; no weight update"},
        "calibration": {"originals": budget, "half_size": budget // 2,
                        "estimator": "per-example absolute CosFace Taylor, BN in eval mode, fp32",
                        "normalization": "OAGP: per condition and layer, divide by mean + 1e-12",
                        "banks": {"clean_A": "half A clean", "clean_B": "half B clean",
                                  "occ_A": "half A occluded", "occ_B": "half B occluded",
                                  "shuf_A": "half A pixel-shuffled", "shuf_B": "half B pixel-shuffled",
                                  "noise_A": "half A per-photo Gaussian noise", "noise_B": "half B per-photo Gaussian noise"},
                        "bank_seconds": {}},
        "methods": {},
    }
    sims = {}
    for name, (_, _, same, folds, _) in inputs.items():
        sims[f"{name}/issame"], sims[f"{name}/fold"] = same, folds

    def evaluate(model, head, masks, prefix):
        entry = {"parameters": parameter_counts(model, head, masks), "metrics": {}}
        for name, (data, pairs, same, folds, conditions) in inputs.items():
            evaluation = evaluate_pairs(model, data, pairs, same, conditions, folds, **embed_kwargs(cfg, dev))
            if not all(np.isfinite(values).all() for values in evaluation["_sims"].values()):
                raise FloatingPointError(f"Non-finite pair similarities: {prefix}/{name}")
            entry["metrics"][name] = drop_per_pair(evaluation)
            for cond, values in evaluation["_sims"].items():
                sims[f"{prefix}/{name}/{cond}"] = values
        return entry

    result["dense"] = evaluate(dense, dense_head, None, "dense")
    for s in bn_seeds:
        # control: recalibrating the unpruned model should leave it (almost) unchanged
        control = copy.deepcopy(dense)
        recal_info = recalibrate_bn_(control, images, recal_idx[s], cfg, s, dev)
        entry = {"bn_recalibration": recal_info, **evaluate(control.eval(), dense_head, None, f"dense_{bn_stage(s)}")}
        if s == seed:
            result["dense_bn_recal"] = entry
        else:
            result.setdefault("dense_bn_recal_draws", {})[bn_stage(s)] = entry
        del control
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pruning-", dir=out.parent) as tmp:
        # Publishing the completed directory makes an interrupted run safe to retry.
        stage = Path(tmp) / "completed"
        stage.mkdir()
        np.savez_compressed(stage / "calibration.npz", half_A_indices=first, half_B_indices=second,
                            half_A_boxes=boxes_first, half_B_boxes=boxes_second)

        # ---- the four shared Taylor banks, only those some selected method needs
        needed = {b for m in methods for b in BANKS_USED[m]}
        views = {"clean_A": (first, None, None), "clean_B": (second, None, None),
                 "occ_A": (first, boxes_first, None), "occ_B": (second, boxes_second, None),
                 "shuf_A": (first, None, "shuffled"), "shuf_B": (second, None, "shuffled"),
                 "noise_A": (first, None, "noise"), "noise_B": (second, None, "noise")}
        banks = {}
        scoring_model = copy.deepcopy(dense).to(memory_format=torch.contiguous_format)
        for b in BANK_ORDER:
            if b in needed:
                idx, bx, kind = views[b]
                if kind:   # randomized copies of the same originals, same identity targets
                    src, lab, rows = randomized_images(images, idx, kind, scoring_seed), remapped[idx], np.arange(len(idx))
                else:
                    src, lab, rows = images, remapped, idx
                with Timer(dev) as tb:
                    banks[b] = taylor_scores(scoring_model, dense_head, scoring_views(src, lab, rows, bx, occ["fill"], dev))
                result["calibration"]["bank_seconds"][b] = tb.elapsed
        del scoring_model
        if save_banks and banks:
            # fp16 relative to the per-layer mean (avoids fp16 underflow), scale kept in fp32.
            arrays = {}
            for b, bank in banks.items():
                for layer, s in bank.items():
                    scale = float(s.mean()) or 1.0
                    arrays[f"{b}/{layer}"] = (s / scale).numpy().astype(np.float16)
                    arrays[f"scale/{b}/{layer}"] = np.float32(scale)
            np.savez_compressed(stage / "condition_scores.npz", **arrays)

        all_masks = {}
        for method in methods:
            with Timer(dev) as scoring:
                scores = _method_scores(method, dense, banks, alpha, scoring_seed)
            used = BANKS_USED[method]
            m_entry = {"label": METHOD_LABEL[method], "banks": list(used),
                       "backward_examples": sum(budget // 2 for _ in used),
                       "aggregation_seconds": scoring.elapsed,
                       "scoring_seconds": scoring.elapsed + sum(result["calibration"]["bank_seconds"][b] for b in used),
                       "sparsities": {}}
            for sp in sparsities:
                key = sparsity_key(sp)
                model, head = copy.deepcopy(dense), copy.deepcopy(dense_head)
                with Timer(dev) as masking:
                    masks = layerwise_masks(scores, sp)
                    device_masks = apply_masks_(model, masks)
                if save_masks:
                    all_masks.update({f"{method}/{key}/{k}": np.packbits(v.cpu().numpy()) for k, v in masks.items()})
                entry = {"masking_seconds": masking.elapsed,
                         "one_shot": evaluate(model, head, device_masks, f"{method}/{key}/one_shot")}
                for s in bn_seeds:
                    recal = copy.deepcopy(model)
                    info = recalibrate_bn_(recal, images, recal_idx[s], cfg, s, dev)
                    evaluated = evaluate(recal.eval(), head, device_masks, f"{method}/{key}/{bn_stage(s)}")
                    if s == seed:
                        entry["bn_recalibration"], entry["bn_recal"] = info, evaluated
                    else:
                        entry.setdefault("bn_recal_draws", {})[bn_stage(s)] = {"bn_recalibration": info, **evaluated}
                    del recal
                if ft_epochs:
                    ft_cfg = cfg
                    if dev.type == "mps":
                        # MPS convolution backward needs contiguous weights and inputs.
                        ft_cfg = {**cfg, "train": {**cfg["train"], "channels_last": False}}
                        model.to(memory_format=torch.contiguous_format)
                    entry["fine_tuning"] = _fine_tune(model, head, device_masks, remapped, train_idx, ft_cfg,
                                                      seed, ft_epochs, ft_lr, ft_warmup_steps, dev)
                    if cfg["train"]["channels_last"]:
                        model.to(memory_format=torch.channels_last)
                    entry["fine_tuned"] = evaluate(model, head, device_masks, f"{method}/{key}/fine_tuned")
                m_entry["sparsities"][key] = entry
                del model, head, masks, device_masks
            result["methods"][method] = m_entry
            del scores
        if save_masks:
            np.savez_compressed(stage / "masks.npz", **all_masks)
        np.savez_compressed(stage / "pair_similarities.npz", **sims)
        save_json(result, stage / "result.json")
        stage.rename(out)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True, help="New directory for results")
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=ALL_METHODS,
                        help="Defaults to the seven primary methods; add shuffled_taylor / noise_taylor as controls")
    parser.add_argument("--sparsity", dest="sparsities", type=float, nargs="+", default=[0.5])
    parser.add_argument("--cache-dir")
    parser.add_argument("--split-path")
    parser.add_argument("--masks-dir", default="results/masks")
    parser.add_argument("--data-label", default="CASIA-WebFace")
    parser.add_argument("--budget", type=int)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--scoring-seed", type=int, default=42)
    parser.add_argument("--ft-epochs", type=int)
    parser.add_argument("--ft-lr", type=float)
    parser.add_argument("--ft-warmup-steps", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--eval-batch-size", type=int)
    parser.add_argument("--test-set", dest="test_sets", action="append", default=[],
                        help="Optional final benchmark after validation settings are fixed (e.g. lfw)")
    parser.add_argument("--no-save-banks", dest="save_banks", action="store_false")
    parser.add_argument("--no-save-masks", dest="save_masks", action="store_false")
    parser.add_argument("--bn-recal", dest="bn_recal_images", type=int,
                        help="Also evaluate each pruned model after re-estimating BatchNorm statistics on N images")
    parser.add_argument("--bn-recal-draws", type=int, default=1,
                        help="Repeat the BN refresh on this many independent draws of N images (first = original)")
    args = parser.parse_args()
    run_pruning(**vars(args))
    print(f"Saved {resolve(args.output) / 'result.json'}")


if __name__ == "__main__":
    main()
