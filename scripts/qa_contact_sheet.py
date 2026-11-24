"""QA contact sheet of indexed shots: middle keyframe + start time + duration + flags.

python scripts/qa_contact_sheet.py --library F:/AME_library --source 1 --out sheet.jpg [--first 48]
       [--flags credits,black] [--cols 8]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from movie_editor.library import Library  # noqa: E402


def fmt(ms: int) -> str:
    s = ms / 1000
    return f"{int(s // 3600)}:{int(s % 3600 // 60):02d}:{s % 60:05.2f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", required=True)
    ap.add_argument("--source", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--first", type=int, default=48)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--flags", default="", help="only shots having any of these flags")
    ap.add_argument("--cols", type=int, default=8)
    a = ap.parse_args()
    with Library.open(a.library) as lib:
        shots = lib.get_shots(a.source)
        want = {f for f in a.flags.split(",") if f}
        if want:
            shots = [s for s in shots if s.flags & want]
        shots = shots[a.offset:a.offset + a.first]
        tiles = []
        for s in shots:
            kfs = lib.get_keyframes(shot_id=s.id)
            img = Image.open(lib.abspath(kfs[len(kfs) // 2].thumb_path)).convert("RGB") if kfs else \
                Image.new("RGB", (384, 216))
            img = img.resize((256, int(256 * img.height / img.width)))
            tile = Image.new("RGB", (256, img.height + 34), (30, 30, 30))
            tile.paste(img, (0, 0))
            d = ImageDraw.Draw(tile)
            d.text((3, img.height + 2), f"#{s.idx} {fmt(s.start_ms)} {s.duration_ms / 1000:.1f}s sc{s.scene_group}"
                   f" q{s.quality:.2f}", fill=(255, 255, 255), font=ImageFont.load_default())
            d.text((3, img.height + 17), ",".join(sorted(s.flags)) or "-", fill=(255, 200, 80),
                   font=ImageFont.load_default())
            tiles.append(tile)
    if not tiles:
        print("no shots")
        return
    th = max(t.height for t in tiles)
    rows = (len(tiles) + a.cols - 1) // a.cols
    sheet = Image.new("RGB", (a.cols * 258, rows * (th + 2)), (0, 0, 0))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % a.cols) * 258, (i // a.cols) * (th + 2)))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(a.out, quality=85)
    print(f"{a.out}: {len(tiles)} shots")


if __name__ == "__main__":
    main()
