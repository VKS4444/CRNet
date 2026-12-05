"""Extract imitation data from gameplay videos (one shard per match found in the video).

  python learn_video.py "path/to/video.mp4" [--debug]

Shards are saved as data/matches/video_<name>_<n>.npz; train_bc.py picks them up with
--pattern "*.npz" (or "video_*.npz" for video-only training).
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from crbot.config import ROOT, load_config
from crbot.storage import DATA_DIR, save_match
from crbot.video import extract


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--debug", action="store_true", help="save a picture of every detected play to calib/video/plays")
    ap.add_argument("--result", type=int, default=1, help="outcome label for these matches (walkthroughs: usually wins)")
    args = ap.parse_args()
    cfg = load_config()
    for v in args.videos:
        stem = re.sub(r"[^A-Za-z0-9]+", "_", Path(v).stem)[:40].strip("_")
        print(f"== {Path(v).name}", flush=True)
        dbg = ROOT / "calib" / "video" / "plays" if args.debug else None
        matches = extract(v, cfg, debug_dir=dbg)
        for n, m in enumerate(matches, 1):
            path = DATA_DIR / f"video_{stem}_{n:02d}.npz"
            save_match(path, m["frames"], m["cards"], m["elixir"], m["card"], m["tile"], args.result)
            print(f"  saved {path.name}", flush=True)
        print(f"   {len(matches)} matches, {sum(int((m['card'] != 4).sum()) for m in matches)} plays", flush=True)


if __name__ == "__main__":
    main()
