"""Extended real-occlusion (ROF) evaluation of pruned models.

Adds to the 50% one-shot ROF pilot (results/pruning/followups/results/real_occlusion):
  * 70% sparsity, Random pruning and the two random-image Taylor controls;
  * each pruned model after a BatchNorm refresh (2,048 CASIA photos, the LFW grid's first draw);
  * optionally, models after one epoch of masked fine-tuning (--fine-tune; needs the GPU).

Masks are recomputed with the CUDA scoring code of src/occprune/prune_run.py, so they equal the masks behind
the LFW grid. ROF embeddings use CPU fp32 with flip averaging, and thresholds are fit on four identity-held-out
folds and tested on the fifth, exactly as in the pilot. Pairs whose photos could not be restored are dropped
(see data/rof/data/restore_log.csv). Each model is written to OUTPUT/models/<name>.json (+ similarities), so an
interrupted run resumes where it stopped.

    python scripts/rof_extended.py run --checkpoint checkpoints/dense_aug_seed42.pt --output results/pruning/rof_extended
    python scripts/rof_extended.py run ... --fine-tune            # adds the fine-tuned stage (GPU)
    python scripts/rof_extended.py summarize --output results/pruning/rof_extended
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from occprune.data import casia_split_path, load_casia, train_indices_and_labels  # noqa: E402
from occprune.faceverif import best_threshold, embed  # noqa: E402
from occprune.pipeline import load_checkpoint  # noqa: E402
from occprune.protocol import calibration_draw, scoring_views, verify_checkpoint_split  # noqa: E402
from occprune.prune_run import (  # noqa: E402
    ALL_METHODS, BANK_ORDER, BANKS_USED, METHOD_LABEL, _fine_tune, _method_scores, bn_recal_indices,
    randomized_images, recalibrate_bn_,
)
from occprune.pruning import apply_masks_, layerwise_masks, taylor_scores  # noqa: E402
from occprune.utils import get_device, load_config, resolve, set_seed  # noqa: E402

PROTOCOL = ROOT / "results/pruning/followups/results/real_occlusion"
CONDITIONS = ("neutral", "masked", "sunglasses")
DETERMINISTIC = ("magnitude",)          # same mask for every scoring seed


def read_rows(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


class ROF:
    """Restored cohort photos and the frozen pairs that only use restored photos."""

    def __init__(self, data_dir: Path):
        status = {r["id"]: r["status"] for r in read_rows(data_dir / "restore_log.csv")}
        ok = {i for i, s in status.items() if s in ("exact", "same_source_decoder_differs")}
        cohort = [r for r in read_rows(PROTOCOL / "cohort.csv") if r["id"] in ok]
        self.ids = [r["id"] for r in cohort]
        self.images = np.stack([np.asarray(Image.open(data_dir / "crops" / f"{i}.png").convert("RGB")) for i in self.ids])
        lookup = {i: k for k, i in enumerate(self.ids)}
        all_pairs = read_rows(PROTOCOL / "pairs.csv")
        self.pairs = [p for p in all_pairs if p["probe"] in lookup and p["reference"] in lookup]
        self.dropped = len(all_pairs) - len(self.pairs)
        self.ref = np.array([lookup[p["reference"]] for p in self.pairs])
        self.probe = np.array([lookup[p["probe"]] for p in self.pairs])
        self.fold = np.array([int(p["fold"]) for p in self.pairs])
        self.cond = np.array([p["condition"] for p in self.pairs])
        self.same = np.array([int(p["same"]) for p in self.pairs], dtype=bool)
        self.keys = [(p["fold"], p["condition"], p["probe"], p["reference"]) for p in self.pairs]

    def similarities(self, model) -> np.ndarray:
        cpu = copy.deepcopy(model).float().to("cpu").eval()
        e = embed(cpu, self.images, device=torch.device("cpu"), batch_size=16, amp="none", channels_last=True, flip=True)
        return np.einsum("ij,ij->i", e[self.ref], e[self.probe])

    def metrics(self, sims: np.ndarray) -> dict:
        """Per condition: threshold on four folds, accuracy on the fifth; mean of the five test folds.
        Also the threshold-free ROC AUC over all pairs of the condition: with 20-30 test pairs per fold one
        flipped pair moves a fold by 3-5 points, while the AUC is stable to small similarity changes."""
        from sklearn.metrics import roc_auc_score
        out = {}
        for c in CONDITIONS:
            accs = []
            for k in sorted(set(self.fold)):
                train, test = (self.cond == c) & (self.fold != k), (self.cond == c) & (self.fold == k)
                thr, _ = best_threshold(sims[train], self.same[train])
                accs.append(float(((sims[test] > thr) == self.same[test]).mean()))
            sel = self.cond == c
            out[c] = {"fold_mean": float(np.mean(accs)), "fold_accs": accs, "pairs": int(sel.sum()),
                      "auc": float(roc_auc_score(self.same[sel], sims[sel]))}
        return out


def run(args):
    torch.set_num_threads(args.threads)
    rof = ROF(resolve(args.data))
    out = resolve(args.output)
    (out / "models").mkdir(parents=True, exist_ok=True)
    dev = get_device(args.device)
    dense, dense_head, meta = load_checkpoint(resolve(args.checkpoint), dev, weights_only=True)
    cfg, seed = copy.deepcopy(meta["config"]), int(meta["seed"])
    split_seed = int(meta.get("split_seed", seed))
    set_seed(seed, cfg["train"]["deterministic"])
    cache = resolve(cfg["data"]["cache_dir"])
    cfg["data"]["cache_dir"] = str(cache)
    images, labels = load_casia(cache)
    split, _ = verify_checkpoint_split(casia_split_path(split_seed), meta)
    train_idx, remapped, _ = train_indices_and_labels(labels, split["holdout_ids"])
    recal_idx = bn_recal_indices(train_idx, args.bn_recal, seed)
    pcfg = load_config().get("prune", {})
    tag = f"ckpt{seed}"
    (out / "protocol.json").write_text(json.dumps({
        "restored_images": len(rof.ids), "pairs_kept": len(rof.pairs), "pairs_dropped": rof.dropped,
        "pairs_by_condition": {c: int((rof.cond == c).sum()) for c in CONDITIONS},
        "bn_recal_images": args.bn_recal, "bn_recal_seed": "checkpoint seed",
        "fine_tuning": {"epochs": 1, "lr": pcfg.get("ft_lr", 0.01), "warmup_steps": pcfg.get("ft_warmup_steps", 0)},
    }, indent=2))

    def record(name, model, info):
        path = out / "models" / f"{name}.json"
        sims = rof.similarities(model)
        np.save(out / "models" / f"{name}_sims.npy", sims.astype(np.float32))
        payload = {"name": name, **info, "metrics": rof.metrics(sims)}
        path.write_text(json.dumps(payload, indent=2))
        print(name, {c: round(100 * v["fold_mean"], 2) for c, v in payload["metrics"].items()}, flush=True)

    def done(name):
        return (out / "models" / f"{name}.json").exists()

    base = {"checkpoint_seed": seed}
    if not done(f"{tag}_dense_one_shot"):
        record(f"{tag}_dense_one_shot", dense, {**base, "method": "dense", "sparsity": 0.0, "stage": "one_shot"})
    if not done(f"{tag}_dense_bn_recal"):
        recal = copy.deepcopy(dense)
        recalibrate_bn_(recal, images, recal_idx, cfg, seed, dev)
        record(f"{tag}_dense_bn_recal", recal, {**base, "method": "dense", "sparsity": 0.0, "stage": "bn_recal"})
        del recal

    stages = ["one_shot", "bn_recal"] + (["fine_tuned"] if args.fine_tune else [])
    for scoring_seed in args.scoring_seeds:
        jobs = []
        for method in args.methods:
            if method in DETERMINISTIC and scoring_seed != args.scoring_seeds[0]:
                continue
            for sp in args.sparsity:
                for stage in stages:
                    if stage == "fine_tuned" and (method not in args.ft_methods or sp not in args.ft_sparsity):
                        continue
                    name = f"{tag}_{method}_s{sp:g}_{stage}_score{scoring_seed}"
                    if not done(name):
                        jobs.append((method, sp, stage, name))
        if not jobs:
            continue
        first, second, boxes_first, boxes_second = calibration_draw(train_idx, 1024, scoring_seed,
                                                                    cfg["occlusion"]["train_ratio"])
        views = {"clean_A": (first, None, None), "clean_B": (second, None, None),
                 "occ_A": (first, boxes_first, None), "occ_B": (second, boxes_second, None),
                 "shuf_A": (first, None, "shuffled"), "shuf_B": (second, None, "shuffled"),
                 "noise_A": (first, None, "noise"), "noise_B": (second, None, "noise")}
        needed = {b for m, *_ in jobs for b in BANKS_USED[m]}
        banks = {}
        scorer = copy.deepcopy(dense).to(memory_format=torch.contiguous_format)
        for b in BANK_ORDER:
            if b in needed:
                idx, bx, kind = views[b]
                if kind:
                    src, lab, rows = randomized_images(images, idx, kind, scoring_seed), remapped[idx], np.arange(len(idx))
                else:
                    src, lab, rows = images, remapped, idx
                banks[b] = taylor_scores(scorer, dense_head, scoring_views(src, lab, rows, bx, cfg["occlusion"]["fill"], dev))
        del scorer
        for method in dict.fromkeys(m for m, *_ in jobs):
            scores = _method_scores(method, dense, banks, 0.5, scoring_seed)
            for sp in dict.fromkeys(s for m, s, *_ in jobs if m == method):
                todo = {stage: name for m, s, stage, name in jobs if m == method and s == sp}
                model, head = copy.deepcopy(dense), copy.deepcopy(dense_head)
                masks = layerwise_masks(scores, sp)
                device_masks = apply_masks_(model, masks)
                info = {**base, "method": method, "sparsity": sp, "scoring_seed": scoring_seed,
                        "kept": int(sum(m.sum().item() for m in masks.values()))}
                if "one_shot" in todo:
                    record(todo["one_shot"], model, {**info, "stage": "one_shot"})
                if "bn_recal" in todo:
                    recal = copy.deepcopy(model)
                    recalibrate_bn_(recal, images, recal_idx, cfg, seed, dev)
                    record(todo["bn_recal"], recal, {**info, "stage": "bn_recal"})
                    del recal
                if "fine_tuned" in todo:
                    ft = _fine_tune(model, head, device_masks, remapped, train_idx, cfg, seed, 1,
                                    pcfg.get("ft_lr", 0.01), pcfg.get("ft_warmup_steps", 0), dev)
                    record(todo["fine_tuned"], model, {**info, "stage": "fine_tuned", "fine_tuning": ft})
                del model, head, masks, device_masks
            del scores


def summarize(args):
    out = resolve(args.output)
    rows = [json.loads(p.read_text()) for p in sorted((out / "models").glob("*.json"))]
    prot = json.loads((out / "protocol.json").read_text())
    import pandas as pd
    aucs = [f"{c}_auc" for c in CONDITIONS]
    df = pd.DataFrame([{**{k: r.get(k) for k in ("checkpoint_seed", "method", "sparsity", "stage", "scoring_seed")},
                        **{c: 100 * r["metrics"][c]["fold_mean"] for c in CONDITIONS},
                        **{f"{c}_auc": 100 * r["metrics"][c]["auc"] for c in CONDITIONS}} for r in rows])
    df.to_csv(out / "metrics_long.csv", index=False)
    g = df.groupby(["checkpoint_seed", "method", "sparsity", "stage"])
    cols = list(CONDITIONS) + aucs
    table = g[cols].mean().join(g[cols].std(ddof=1).add_suffix("_sd")).join(g.size().rename("n_models")).reset_index()
    table.to_csv(out / "summary.csv", index=False)
    order = {m: i for i, m in enumerate(("dense",) + ALL_METHODS)}
    stage_order = {"one_shot": 0, "bn_recal": 1, "fine_tuned": 2}
    label = {**METHOD_LABEL, "dense": "Dense-Aug (unpruned)", "oagp": "OAGP (α = 0.5)", "oagp_max": "Condition-Max",
             "shuffled_taylor": "Shuffled-Taylor", "noise_taylor": "Noise-Taylor"}
    stage_label = {"one_shot": "one-shot", "bn_recal": "BN refresh", "fine_tuned": "1-epoch fine-tune"}
    lines = ["# Real occlusions (ROF): sparsity, BN refresh and fine-tuning", "",
             f"Accuracy (%) on {prot['pairs_kept']} frozen ROF pairs "
             f"({', '.join(f'{c} {n}' for c, n in prot['pairs_by_condition'].items())}); "
             f"{prot['pairs_dropped']} pairs of the pilot were dropped because a source photo changed or "
             "disappeared. Thresholds are fit on four identity-held-out folds and tested on the fifth; values "
             "are the mean of the five test folds, then the mean (± SD) over scoring seeds 42–44. With 20–30 "
             "test pairs per fold, one flipped pair moves a fold by 3–5 points, so accuracy differences of 1–3 "
             "points are within noise. AUC is the threshold-free ROC area over all pairs of the condition and is "
             "the more stable basis for comparing methods.", "",
             "| Method | Sparsity | Stage | Neutral acc | Mask acc | Sunglasses acc | Neutral AUC | Mask AUC | Sunglasses AUC |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    table["o"] = table.method.map(order)
    table["so"] = table.stage.map(stage_order)
    for _, r in table.sort_values(["checkpoint_seed", "sparsity", "so", "o"]).iterrows():
        cells = []
        for c in cols:
            sd = "" if r.n_models < 2 or pd.isna(r[f"{c}_sd"]) else f" ± {r[f'{c}_sd']:.2f}"
            cells.append(f"{r[c]:.2f}{sd}")
        sp = "—" if r.sparsity == 0 else f"{int(round(r.sparsity * 100))}%"
        lines.append(f"| {label[r.method]} | {sp} | {stage_label[r.stage]} | " + " | ".join(cells) + " |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("run")
    r.add_argument("--checkpoint", required=True)
    r.add_argument("--output", required=True)
    r.add_argument("--data", default="data/rof/data")
    r.add_argument("--methods", nargs="+", default=list(ALL_METHODS), choices=ALL_METHODS)
    r.add_argument("--sparsity", type=float, nargs="+", default=[0.5, 0.7])
    r.add_argument("--scoring-seeds", type=int, nargs="+", default=[42, 43, 44])
    r.add_argument("--bn-recal", type=int, default=2048)
    r.add_argument("--fine-tune", action="store_true")
    r.add_argument("--ft-methods", nargs="+", default=["magnitude", "clean_taylor", "occ_taylor", "oagp_max"])
    r.add_argument("--ft-sparsity", type=float, nargs="+", default=[0.7])
    r.add_argument("--device", default="auto")
    r.add_argument("--threads", type=int, default=6)
    s = sub.add_parser("summarize")
    s.add_argument("--output", required=True)
    a = p.parse_args()
    run(a) if a.mode == "run" else summarize(a)


if __name__ == "__main__":
    main()
