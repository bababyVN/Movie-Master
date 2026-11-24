"""Create a test SRT from plain text (simulated narration timing) or a lorem script of N minutes.

  python scripts/make_srt.py --text samples/rita_ch12.txt --out rita.srt
  python scripts/make_srt.py --lorem-minutes 65 --out long.srt
"""
import argparse
from pathlib import Path

from movie_editor.synthetic import lorem_script, text_to_srt

parser = argparse.ArgumentParser()
parser.add_argument("--text", type=Path)
parser.add_argument("--lorem-minutes", type=float)
parser.add_argument("--wpm", type=int, default=150)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
text = args.text.read_text(encoding="utf-8") if args.text else lorem_script(args.lorem_minutes, args.wpm, seed=args.seed)
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(text_to_srt(text, args.wpm, args.seed), encoding="utf-8")
print(f"wrote {args.out}")
