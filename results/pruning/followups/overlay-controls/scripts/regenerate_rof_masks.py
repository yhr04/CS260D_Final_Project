"""Rebuild seven archived 50% masks and validate their byte identities against the ROF manifest."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from occprune.faceverif import CosFaceHead, build_face_resnet18
from occprune.pruning import condition_scores, layerwise_masks, magnitude_scores, taylor_scores
from occprune.protocol import scoring_views
from occprune.utils import set_seed
from pixel_shuffle_taylor import CHECKPOINT, checked, get_calibration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "checkpoint", "manifest", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", default=(42, 43, 44), type=int, choices=(42, 43, 44))
    args = parser.parse_args()
    checked(args.checkpoint, CHECKPOINT)
    with args.manifest.open() as stream:
        digests = {(r["method"], r["scoring_seed"]): r["mask_sha256"] for r in csv.DictReader(stream)}
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    meta = state["meta"]
    cfg = meta["config"]
    spec = cfg["model"]
    device = torch.device("mps")
    torch.set_num_threads(5)
    model = build_face_resnet18(spec["embedding_dim"], pretrained=False)
    head = CosFaceHead(spec["embedding_dim"], meta["n_classes"], spec["scale"], spec["margin"])
    model.load_state_dict(state["model"], strict=True)
    head.load_state_dict(state["head"], strict=True)
    model = model.to(device=device, memory_format=torch.contiguous_format).eval()
    head = head.to(device).eval()
    set_seed(42, cfg["train"]["deterministic"])
    args.output.mkdir(exist_ok=True, parents=True)

    def save(name, seed, scores):
        masks = layerwise_masks(scores, 0.50)
        assert len(masks) == 19 and sum(int(m.sum()) for m in masks.values()) == 5578752
        file = args.output / (name + ("" if seed == "deterministic" else "_s" + seed) + ".npz")
        np.savez_compressed(file, **{k: np.packbits(v.numpy()) for k, v in masks.items()})
        checked(file, digests[name, seed])
        print("Verified", file.name, flush=True)

    save("magnitude", "deterministic", magnitude_scores(model))
    for seed in args.seeds:
        images, labels, _, all_boxes, _ = get_calibration(args, seed, cfg)
        def bank(indices, boxes):
            views = scoring_views(images, labels, indices, boxes, cfg["occlusion"]["fill"], device)
            return taylor_scores(model, head, views)
        clean = bank(np.arange(512), None)
        occ = bank(np.arange(512, 1024), all_boxes[512:])
        for name, scoring in (("oagp", "alpha_weighted"), ("condition_max", "condition_max")):
            save(name, str(seed), condition_scores(clean, occ, method=scoring, alpha=0.5))


if __name__ == "__main__":
    main()
