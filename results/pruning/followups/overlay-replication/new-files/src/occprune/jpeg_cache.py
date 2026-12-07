"""Read canonical CASIA RGB arrays directly from the source ZIP on space-limited machines."""
import io
import mmap
import struct
import zipfile
import zlib
from pathlib import Path

import numpy as np
from PIL import Image


class JpegArchiveImages:
    dtype = np.dtype(np.uint8)

    def __init__(self, cache):
        cache = Path(cache)
        self.rows = np.load(cache / "casia_jpeg_index.npy", mmap_mode="r")
        self.shape = (len(self.rows), 112, 112, 3)
        with (cache / "source.zip").open("rb") as archive:
            self.data = mmap.mmap(archive.fileno(), 0, access=mmap.ACCESS_READ)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, indices):
        if isinstance(indices, slice):
            indices = np.arange(len(self))[indices]
        indices = np.asarray(indices)
        output = np.empty((indices.size, 112, 112, 3), np.uint8)
        for target, row in zip(output, self.rows[indices.reshape(-1)]):
            offset, size, crc = map(int, row)
            name_len, extra_len = struct.unpack_from("<HH", self.data, offset + 26)
            start = offset + 30 + name_len + extra_len
            jpg = zlib.decompress(self.data[start:start + size], -15)
            if zlib.crc32(jpg) != crc:
                raise ValueError(f"Invalid image checksum at ZIP offset {offset}")
            with Image.open(io.BytesIO(jpg)) as im:
                target[:] = np.asarray(im.convert("RGB"))
        return output.reshape((*indices.shape, 112, 112, 3))


def prepare_jpeg_index(cache, archive):
    from .data import _ID_RE

    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as source:
        rows = []
        for entry in source.infolist():
            if not entry.filename.lower().endswith(".jpg"):
                continue
            identity, _, photo = _ID_RE.search(entry.filename).groups()
            if entry.compress_type != zipfile.ZIP_DEFLATED:
                raise ValueError(f"Unexpected compression for {entry.filename}")
            rows.append((int(identity), int(photo), entry.header_offset, entry.compress_size, entry.CRC))
    rows.sort()
    array = np.array(rows, dtype=np.uint64)
    _, labels = np.unique(array[:, 0], return_inverse=True)
    np.save(cache / "casia_labels.npy", labels.astype(np.int32))
    np.save(cache / "casia_jpeg_index.npy", array[:, 2:])
    link = cache / "source.zip"
    if not link.exists():
        link.symlink_to(Path(archive).resolve())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--source-zip", required=True)
    args = parser.parse_args()
    prepare_jpeg_index(args.cache_dir, args.source_zip)
