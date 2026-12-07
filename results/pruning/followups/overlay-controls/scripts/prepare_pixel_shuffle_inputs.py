"""Build the compact CASIA calibration sets from the official WebFace archive; reuse a verified LFW cache."""
import argparse
import json
import subprocess
import sys
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile

import numpy as np
from PIL import Image


def decode_archive(source, names, out_file):
    images = np.empty((len(names), 112, 112, 3), dtype=np.uint8)
    with zipfile.ZipFile(source) as archive:
        for j, name in enumerate(names):
            with Image.open(io.BytesIO(archive.read(name))) as im:
                images[j] = np.asarray(im.convert("RGB"))
    np.save(out_file, images)


def main():
    from occprune.data import _list_webface, train_indices_and_labels
    from occprune.protocol import calibration_draw
    from pixel_shuffle_taylor import CAL_SHA, LFW, REPO, checked

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--webface-zip", required=True, type=Path)
    parser.add_argument("--lfw-cache", required=True, type=Path, help="pairs_lfw.npz produced by occprune.data.build_pairs_cache")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--decoder-python", help="Optional separate interpreter with the original JPEG decoder")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = args.webface_zip.resolve()
    checked(args.lfw_cache, LFW)
    split = REPO / "results/splits/split_seed42.npz"
    checked(split, "9f4057a3cd3aa2a8d466886e4a27d575e8b39dce659931c9bc9a3fb625474c95")
    with np.load(split, allow_pickle=False) as s:
        holdout = s["holdout_ids"]
    names, labels = _list_webface(source)
    train, targets, nclass = train_indices_and_labels(labels, holdout)
    if (len(train), nclass) != (481210, 10361):
        raise ValueError("Unexpected WebFace training set")
    for seed, (metadata_sha, image_sha) in CAL_SHA.items():
        dest = output / ("casia" if seed == 42 else f"scoring_seed{seed}")
        if dest.is_dir():
            checked(dest / "calibration.npz", metadata_sha)
            checked(dest / "calibration_images.npy", image_sha)
            continue
        a, b, _, boxes_b = calibration_draw(train, 1024, seed, (0.1, 0.3))
        orig = np.concatenate((a, b))
        with TemporaryDirectory(dir=output) as tmp:
            stage = Path(tmp) / "complete"
            stage.mkdir()
            np.savez(stage / "calibration.npz", clean_indices=a, occluded_indices=b, boxes=boxes_b,
                     targets=targets[orig], original_class_ids=labels[orig])
            jpg_names = [names[i] for i in orig]
            image_file = stage / "calibration_images.npy"
            if args.decoder_python:
                members = Path(tmp) / "members.json"
                members.write_text(json.dumps(jpg_names))
                subprocess.run([args.decoder_python, __file__, "_decode", str(source), str(members),
                                str(image_file)], check=True)
            else:
                decode_archive(source, jpg_names, image_file)
            checked(stage / "calibration.npz", metadata_sha)
            checked(stage / "calibration_images.npy", image_sha)
            stage.rename(dest)
        print(f"seed {seed}: official image, label and selection hashes verified", flush=True)
    lfw_dir = output / "lfw"
    lfw_dir.mkdir(exist_ok=True)
    link = lfw_dir / "pairs_lfw.npz"
    if not link.exists():
        os.symlink(args.lfw_cache.resolve(), link)
    checked(link, LFW)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "_decode":
        decode_archive(Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text()), Path(sys.argv[4]))
    else:
        main()
