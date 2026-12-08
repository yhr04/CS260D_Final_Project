"""Restore the frozen ROF cohort when the local JPEG decoder differs from the original one.

prepare_rof.py --restore requires identical crop pixels, which needs the exact libjpeg build used originally.
This script accepts a photo when its downloaded source bytes match the recorded source SHA-256 (the same
published file), saves the crop decoded locally, and records whether the crop pixels match exactly and, if
not, the decoder difference cannot be measured here. Photos whose source bytes changed or are unavailable
are listed and skipped.

    python scripts/rof_restore_relaxed.py UPSTREAM OUTPUT COHORT_CSV
"""
import csv
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "results/pruning/followups/overlay-controls/scripts"))
import prepare_rof as rof  # noqa: E402

SUFFIX = {"neutral": "", "masked": "_wearing_mask", "sunglasses": "_wearing_sunglasses"}


def restore_one(entry, upstream, crops):
    path = crops / (entry["id"] + ".png")
    p = upstream / "ROF" / entry["condition"] / (entry["identity"] + SUFFIX[entry["condition"]] + ".pkl")
    try:
        with p.open("rb") as f:
            row = rof.AnnotationReader(f).load()[entry["source_key"]]
        image, raw_sha = rof.get_image(row)
    except Exception as exc:   # network or decoding failure
        return {"id": entry["id"], "status": f"unavailable:{type(exc).__name__}"}
    if raw_sha != entry["source_sha256"]:
        return {"id": entry["id"], "status": "source_changed"}
    exact = hashlib.sha256(image.tobytes()).hexdigest() == entry["crop_sha256"]
    image.save(path)
    return {"id": entry["id"], "status": "exact" if exact else "same_source_decoder_differs",
            "local_crop_sha256": hashlib.sha256(image.tobytes()).hexdigest()}


def main():
    upstream, out, cohort_csv = map(Path, sys.argv[1:4])
    crops = out / "crops"
    crops.mkdir(parents=True, exist_ok=True)
    with cohort_csv.open(newline="") as f:
        cohort = list(csv.DictReader(f))
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(lambda e: restore_one(e, upstream, crops), cohort))
    with (out / "restore_log.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "status", "local_crop_sha256"])
        w.writeheader()
        w.writerows(rows)
    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    (out / "restore_summary.json").write_text(json.dumps(counts, indent=2))
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
