"""QA contact sheet of rendered clips: middle frame + clip id + person + score.

  python scripts/clip_sheet.py OUT_DIR [--cols 6] [--first 1 --count 36] [--sheet path.jpg]
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("out", type=Path)
parser.add_argument("--cols", type=int, default=6)
parser.add_argument("--first", type=int, default=1)
parser.add_argument("--count", type=int, default=36)
parser.add_argument("--sheet", type=Path)
args = parser.parse_args()

clips = json.loads((args.out / "timeline.json").read_text(encoding="utf-8"))["clips"]
clips = [c for c in clips if c["clip_id"] >= args.first][: args.count]
tiles = []
for c in clips:
    cap = cv2.VideoCapture(str(args.out / "clips" / c["filename"]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, c["frames"] // 2)
    ok, frame = cap.read()
    cap.release()
    frame = cv2.resize(frame, (320, 180)) if ok else np.zeros((180, 320, 3), np.uint8)
    cv2.rectangle(frame, (0, 0), (320, 22), (0, 0, 0), -1)
    person = (c.get("persons") or ["-"])[0][:12]
    score = c.get("match_score") or 0
    cv2.putText(frame, f"{c['clip_id']} {person} {score:.2f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    tiles.append(frame)
while len(tiles) % args.cols:
    tiles.append(np.zeros((180, 320, 3), np.uint8))
sheet = np.vstack([np.hstack(tiles[i:i + args.cols]) for i in range(0, len(tiles), args.cols)])
target = args.sheet or args.out / "clip_sheet.jpg"
ok, data = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
data.tofile(str(target))
print(f"sheet: {target}")
for c in clips:
    print(c["clip_id"], c.get("film"), round((c.get("source_start_ms") or 0) / 1000), c.get("confidence"), c["narration"][:60])
