"""Fast content fingerprint for large media files.

fingerprint = size + sha1 over the first and last MiB plus 8 evenly spaced 1 MiB blocks.
Reads at most 10 MiB regardless of file size, so multi-GB files hash in well under a second.
The file name/path is not part of the hash: a renamed or moved copy gives the same fingerprint.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

BLOCK = 1 << 20
SAMPLES = 8
FINGERPRINT_VERSION = "v1"


def fingerprint_file(path: str | Path) -> str:
    p = Path(path)
    size = p.stat().st_size
    h = hashlib.sha1()
    h.update(str(size).encode())
    with p.open("rb") as f:
        if size <= BLOCK * (SAMPLES + 2):
            h.update(f.read())
        else:
            offsets = [0] + [int((size - BLOCK) * (i + 1) / (SAMPLES + 1)) for i in range(SAMPLES)] + [size - BLOCK]
            for off in offsets:
                f.seek(off)
                h.update(f.read(BLOCK))
    return f"{FINGERPRINT_VERSION}-{size:x}-{h.hexdigest()[:32]}"
