"""Recover up to three real photos per subject/condition from ROF author annotations.

Use a fresh output directory. Each run fixes the ordering of source records before
any network call; retrieved crops and their hashes form the frozen input to evaluation.
"""
import argparse
import csv
import hashlib
import io
import json
import pickle
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from PIL import Image
import requests


TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                     [41.5493, 92.3655], [70.7299, 92.2041]])
CONDITIONS = ["neutral", "masked", "sunglasses"]
REV = "c927509a039ad9e74d15705f1af99a6a7ae7d3b7"


def digest(value):
    return hashlib.sha256(value).hexdigest()


class AnnotationReader(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
            ("numpy.core.multiarray", "scalar"): np.core.multiarray.scalar,
            ("numpy.core.multiarray", "_reconstruct"): np.core.multiarray._reconstruct,
        }
        return allowed[(module, name)]


def landmarks(face):
    pts = face.get("keypoints", face)
    return np.array([pts["left_eye"], pts["right_eye"], pts["nose"],
                     pts.get("mouth_left", pts.get("left_mouth")),
                     pts.get("mouth_right", pts.get("right_mouth"))], dtype=np.float64)


def aligned_face(photo, pts):
    x, y = TEMPLATE.T
    design = np.zeros((10, 4))
    design[::2] = np.stack((x, -y, np.ones(5), np.zeros(5)), axis=1)
    design[1::2] = np.stack((y, x, np.zeros(5), np.ones(5)), axis=1)
    a, b, dx, dy = np.linalg.lstsq(design, pts.ravel(), rcond=None)[0]
    scale = np.hypot(a, b)
    residual = (design @ [a, b, dx, dy]).reshape(5, 2) - pts
    if not np.isfinite(pts).all() or scale <= 0 or np.sqrt((residual**2).sum(1).mean()) / scale > 11:
        raise ValueError("landmark_fit")
    if np.min(pts) < 0 or np.max(pts[:, 0]) >= photo.width or np.max(pts[:, 1]) >= photo.height:
        raise ValueError("landmarks_outside")
    return photo.convert("RGB").transform((112, 112), Image.Transform.AFFINE,
                                          (a, -b, dx, b, a, dy), Image.Resampling.BILINEAR)


def get_image(row):
    if urlparse(row["url"]).scheme not in ("http", "https"):
        raise ValueError("unsupported_url")
    with requests.get(row["url"], timeout=(3.5, 5), stream=True,
                      headers={"User-Agent": "Academic face-verification research; ROF source retrieval"}) as reply:
        reply.raise_for_status()
        data = bytearray()
        for chunk in reply.iter_content(65536):
            data.extend(chunk)
            if len(data) > 16 * 1024**2:
                raise ValueError("over_16mb")
    with Image.open(io.BytesIO(data)) as im:
        if im.width * im.height > 32_000_000:
            raise ValueError("oversize_pixels")
        return aligned_face(im, landmarks(row["faces"][0])), digest(data)


def collect(job):
    person, cond, file, out, limit = job
    with file.open("rb") as stream:
        candidates = AnnotationReader(stream).load()
    attempts, photos = [], []
    used = set()
    for key, row in sorted(candidates.items(), key=lambda item: digest(str(item[0]).encode())):
        itemid = digest(f"{cond}/{person}/{key}".encode())[:18]
        attempt = dict(id=itemid, identity=person, condition=cond, source_key=key,
                       url_sha256=digest(row["url"].encode()))
        if len(row["faces"]) != 1:
            attempts.append(dict(attempt, status="not_one_annotated_face"))
            continue
        try:
            img, raw_sha = get_image(row)
            crop_sha = digest(img.tobytes())
            if crop_sha in used:
                raise ValueError("duplicate_crop")
            used.add(crop_sha)
            img.save(out / "crops" / (itemid + ".png"))
            photos.append(dict(attempt, source_sha256=raw_sha, crop_sha256=crop_sha))
            attempts.append(dict(attempt, status="saved"))
        except Exception as exc:
            reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            if isinstance(exc, requests.HTTPError) and exc.response is not None:
                reason = "http_" + str(exc.response.status_code)
            attempts.append(dict(attempt, status=reason[:80]))
        if len(photos) == limit:
            break
    return photos, attempts


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def restore(args):
    with args.restore.open(newline="") as f:
        cohort = list(csv.DictReader(f))
    missing = []
    for entry in cohort:
        path = args.output / "crops" / (entry["id"] + ".png")
        if path.exists():
            with Image.open(path) as im:
                if digest(im.convert("RGB").tobytes()) == entry["crop_sha256"]:
                    continue
        person, cond = entry["identity"], entry["condition"]
        suffix = {"neutral":"", "masked":"_wearing_mask", "sunglasses":"_wearing_sunglasses"}[cond]
        p = args.upstream / "ROF" / cond / (person+suffix+".pkl")
        try:
            with p.open("rb") as f:
                annotations = AnnotationReader(f).load()
            row = annotations[entry["source_key"]]
            image, raw_sha = get_image(row)
            if raw_sha != entry["source_sha256"] or digest(image.tobytes()) != entry["crop_sha256"]:
                raise ValueError("published image bytes changed")
            image.save(path)
        except Exception as exc:
            missing.append((entry["id"],type(exc).__name__))
    if missing:
        raise SystemExit(f"Frozen images unavailable or changed: {missing}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--restore", type=Path, help="Download precisely the frozen cohort.csv; validate source and pixel hashes")
    args = parser.parse_args()
    dest = args.output
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "crops").mkdir(exist_ok=True)
    if args.restore:
        restore(args)
        return
    subjects = {}
    for cond in CONDITIONS:
        for p in sorted((args.upstream / "ROF" / cond).glob("*.pkl")):
            person = p.stem.removesuffix("_wearing_mask").removesuffix("_wearing_sunglasses")
            subjects.setdefault(person, {})[cond] = p
    jobs = [(person, cond, folders[cond], dest, args.limit)
            for person, folders in sorted(subjects.items()) if all(c in folders for c in CONDITIONS)
            and all(folders[c].stat().st_size > 8 for c in CONDITIONS) for cond in CONDITIONS]
    import concurrent.futures
    all_photos, all_attempts = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(collect, job) for job in jobs]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            photos, attempts = fut.result()
            all_photos.extend(photos)
            all_attempts.extend(attempts)
            if i % 15 == 0:
                print(f"{i}/{len(jobs)} subject/condition jobs, {len(all_photos)} retrieved photos", flush=True)
    all_photos.sort(key=lambda r: r["id"])
    all_attempts.sort(key=lambda r: r["id"])
    write_csv(dest / "available.csv", all_photos)
    write_csv(dest / "retrieval_log.csv", all_attempts)
    (dest / "retrieval.json").write_text(json.dumps({
        "upstream": REV, "eligible_annotated_identities": len(jobs) // 3,
        "per_cell_target": args.limit, "attempted_records": len(all_attempts),
        "retrieval_status": dict(Counter(r["status"] for r in all_attempts)),
        "saved_by_condition": dict(Counter(r["condition"] for r in all_photos)),
    }, indent=2))


if __name__ == "__main__":
    main()
