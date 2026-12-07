"""Freeze an identity-disjoint ROF pair set or evaluate a saved pruning mask on it."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


def read_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stable(value):
    return hashlib.sha256(("rof-v1/" + value).encode()).hexdigest()


def fingerprint(im):
    x = np.array(im.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    return int.from_bytes(np.packbits(x[:, 1:] >= x[:, :-1]).tobytes(), "big")


def freeze(args):
    rows = read_rows(args.data / "available.csv")
    excluded = {v["id"] for v in read_rows(args.exclusions)}
    if excluded.difference(r["id"] for r in rows):
        raise ValueError("Unrecognised exclusion ID")
    selected = []
    seen_raw, seen_url, seen_hash = set(), set(), []
    duplicates = []
    for row in sorted(rows, key=lambda r: stable(r["id"])):
        if row["id"] in excluded:
            continue
        fp = fingerprint(Image.open(args.data / "crops" / (row["id"] + ".png")))
        if row["source_sha256"] in seen_raw or row["url_sha256"] in seen_url or any(
            (fp ^ item).bit_count() <= 5 for item in seen_hash
        ):
            duplicates.append(row["id"])
            continue
        selected.append(row)
        seen_raw.add(row["source_sha256"])
        seen_url.add(row["url_sha256"])
        seen_hash.append(fp)
    by_subject = defaultdict(lambda: defaultdict(list))
    for r in selected:
        by_subject[r["identity"]][r["condition"]].append(r["id"])
    ids = sorted([person for person, rs in by_subject.items()
                  if len(rs["neutral"]) >= 2 and all(rs[c] for c in ("masked", "sunglasses"))], key=stable)
    if len(ids) < 10:
        raise ValueError("Not enough common identities for five identity-disjoint folds")
    folds = np.array_split(ids, 5)
    pairs = []
    selected_by_id = {r["id"]:r for r in selected}
    mapping = {}
    for k, group in enumerate(folds):
        group = list(group)
        for j, who in enumerate(group):
            mapping[who] = k
            ref = sorted(by_subject[who]["neutral"], key=stable)[0]
            for cond in ("neutral", "masked", "sunglasses"):
                probes = sorted(set(by_subject[who][cond]) - {ref}, key=stable)
                for t, probe in enumerate(probes):
                    # A nonzero cyclic offset within THIS fold retains identity-level separation.
                    other = group[(j + 1 + (t % (len(group)-1))) % len(group)]
                    imp = sorted(by_subject[other]["neutral"], key=stable)[0]
                    for ref_id, match in [(ref, 1), (imp, 0)]:
                        pairs.append(dict(fold=k, condition=cond, probe=probe, reference=ref_id, same=match))
    imgs = sorted({r[c] for r in pairs for c in ("reference","probe")})
    cohort = [dict(selected_by_id[i], fold=mapping[selected_by_id[i]["identity"]]) for i in imgs]
    for pair in pairs:
        for k in ("probe","reference"):
            assert mapping[selected_by_id[pair[k]]["identity"]] == pair["fold"]
        assert (selected_by_id[pair["probe"]]["identity"] == selected_by_id[pair["reference"]]["identity"]) == bool(pair["same"])
    args.output.mkdir(parents=True, exist_ok=True)
    write_rows(args.output / "cohort.csv", cohort)
    write_rows(args.output / "pairs.csv", pairs)
    (args.output/"protocol.json").write_text(json.dumps({
        "source_commit":"c927509a039ad9e74d15705f1af99a6a7ae7d3b7",
        "ids":len(ids), "fold_sizes":[len(f) for f in folds], "available":len(rows),
        "visual_exclusions":len(excluded), "duplicate_removals":duplicates,
        "n_unique_images":len(imgs), "images_by_condition":dict(Counter(r["condition"] for r in cohort)),
        "pairs_by_condition":dict(Counter(r["condition"] for r in pairs)),
        "pairs_sha256":hashlib.sha256((args.output/"pairs.csv").read_bytes()).hexdigest()
    },indent=2))


def evaluate(args):
    import torch
    from occprune.faceverif import build_face_resnet18, embed, best_threshold
    from occprune.pruning import apply_masks_, prunable_layers
    torch.set_num_threads(args.threads)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = build_face_resnet18(state["meta"]["config"]["model"]["embedding_dim"], pretrained=False).eval()
    model.load_state_dict(state["model"], strict=True)
    mask_digest = None
    if args.mask:
        masks = {}
        layers = prunable_layers(model)
        with np.load(args.mask, allow_pickle=False) as packed:
            if set(packed.files) != set(layers):
                raise ValueError("Mask layers do not match model")
            for name, layer in layers.items():
                raw = packed[name]
                n = layer.weight.numel()
                if raw.dtype != np.uint8 or raw.size != (n+7)//8:
                    raise ValueError("Expected packed uint8 masks")
                bits = np.unpackbits(raw, count=n).astype(bool)
                if bits.sum() != n//2:
                    raise ValueError("Expected exactly 50 percent sparsity for " + name)
                masks[name] = torch.from_numpy(bits.reshape(layer.weight.shape))
        apply_masks_(model, masks)
        mask_digest = hashlib.sha256(args.mask.read_bytes()).hexdigest()
    cohort = read_rows(args.protocol/"cohort.csv")
    images = []
    for r in cohort:
        im = np.asarray(Image.open(args.data/"crops"/(r["id"]+".png")).convert("RGB"))
        if hashlib.sha256(im.tobytes()).hexdigest() != r["crop_sha256"]:
            raise ValueError("Frozen crop digest changed for " + r["id"])
        images.append(im)
    lookup = {r["id"]:i for i,r in enumerate(cohort)}
    embs = embed(model, np.stack(images), device=torch.device("cpu"), batch_size=16,
                 amp="none", channels_last=True, flip=True)
    pairs = read_rows(args.protocol/"pairs.csv")
    folds, cond, y = (np.array([r[key] for r in pairs], dtype=dtype)
                      for key,dtype in [("fold", int), ("condition",str),("same",int)])
    sim = np.array([embs[lookup[r["reference"]]] @ embs[lookup[r["probe"]]] for r in pairs])
    pred_rows, metrics = [], []
    for condition in sorted(set(cond)):
        for fold in sorted(set(folds)):
            train = (cond==condition) & (folds!=fold)
            test = (cond==condition) & (folds==fold)
            thr,_ = best_threshold(sim[train], y[train].astype(bool))
            pred = sim[test] > thr
            correct = pred == y[test]
            metrics.append(dict(condition=condition, fold=int(fold), pairs=int(test.sum()),
                                accuracy=float(correct.mean()), threshold=float(thr)))
            for i, hit in zip(np.flatnonzero(test),correct):
                pred_rows.append(dict(**pairs[i], similarity=float(sim[i]),correct=int(hit)))
    groups = {}
    for c in sorted(set(cond)):
        acc = [r['accuracy'] for r in metrics if r['condition']==c]
        groups[c] = dict(fold_mean=float(np.mean(acc)),fold_min=min(acc),fold_max=max(acc),
                         pair_count=int((cond==c).sum()))
    payload = dict(method=args.name, checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                   mask_sha256=mask_digest, pairs_sha256=hashlib.sha256((args.protocol/"pairs.csv").read_bytes()).hexdigest(),
                   torch_version=str(torch.__version__), precision="CPU fp32, flip-summed embeddings", metrics=metrics,
                   summary=groups)
    args.output.mkdir(parents=True, exist_ok=True)
    write_rows(args.output/(args.name+"_pairs.csv"), pred_rows)
    (args.output/(args.name+".json")).write_text(json.dumps(payload,indent=2))
    print(args.name, groups, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    p = ap.add_subparsers(dest="mode", required=True)
    pair = p.add_parser("pairs")
    pair.add_argument("--data", type=Path, required=True)
    pair.add_argument("--exclusions", type=Path, required=True)
    pair.add_argument("--output", type=Path, required=True)
    val = p.add_parser("evaluate")
    for name in ("data","protocol","checkpoint","output"):
        val.add_argument("--"+name, type=Path, required=True)
    val.add_argument("--mask", type=Path)
    val.add_argument("--name")
    val.add_argument("--models", type=Path, help="CSV with name and optional packed-mask path for each model")
    val.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    if args.mode == "pairs":
        freeze(args)
    elif args.models:
        import torch
        torch.set_num_interop_threads(1)
        for spec in read_rows(args.models):
            args.name = spec["name"]
            args.mask = Path(spec["path"]) if spec["path"] else None
            evaluate(args)
    elif args.name:
        evaluate(args)
    else:
        ap.error("pass --models or --name")


if __name__ == "__main__":
    main()
