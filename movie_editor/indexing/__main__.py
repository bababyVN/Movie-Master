"""python -m movie_editor.indexing <paths...> --library DIR [--workers N] [--force] [--hwaccel none|cuda|auto]"""
from __future__ import annotations

import argparse
import sys
import time

from .pipeline import index_sources


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m movie_editor.indexing", description="Index source films.")
    ap.add_argument("paths", nargs="+", help="video files or folders")
    ap.add_argument("--library", required=True, help="library directory")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--force", action="store_true", help="re-index even if cached")
    ap.add_argument("--hwaccel", default="none", choices=["none", "cuda", "auto"])
    a = ap.parse_args(argv)
    t0 = time.time()
    results = index_sources(a.paths, a.library, workers=a.workers, force=a.force, hwaccel=a.hwaccel,
                            progress=lambda m: print(m, flush=True))
    failed = sum(r.status == "failed" for r in results)
    print(f"done: {len(results)} sources ({sum(r.status == 'cached' for r in results)} cached, {failed} failed) "
          f"in {time.time() - t0:.1f} s")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
