"""Measure win rate of checkpoints in live Training Camp matches -> runs/winrate.jsonl

  python evaluate.py --ckpts runs/ckpt/bc_epoch_001.pt runs/ckpt/bc_epoch_010.pt runs/ckpt/bc_best.pt --matches 5
  python evaluate.py --every 5 --matches 3      # every 5th BC epoch + best + rl_latest
"""
from __future__ import annotations

import argparse

import torch

from crbot.adb import ADB
from crbot.agent import Agent, restart_match
from crbot.config import load_config
from crbot.model import load_ckpt
from crbot.runlog import CKPT_DIR, WINRATE, append
from crbot.vision import Vision


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="*")
    ap.add_argument("--every", type=int, default=0)
    ap.add_argument("--matches", type=int, default=3)
    args = ap.parse_args()

    ckpts = list(args.ckpts or [])
    if args.every:
        bc = sorted(CKPT_DIR.glob("bc_epoch_*.pt"))
        ckpts += [str(p) for i, p in enumerate(bc) if i == 0 or (i + 1) % args.every == 0 or p == bc[-1]]
        ckpts += [str(p) for p in (CKPT_DIR / "rl_latest.pt",) if p.exists()]
    if not ckpts:
        raise SystemExit("No checkpoints given.")

    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adb, vision = ADB(cfg), Vision(cfg)
    print("Start a Training Camp match; the rest are restarted automatically.")
    try:
        for path in ckpts:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            agent = Agent(cfg, load_ckpt(path, device), device, "greedy")
            res = []
            for _ in range(args.matches):
                log = agent.play_match(adb, vision, wait_start=180)
                res.append(log.result)
                print(f"{path}: {log.result} ({log.plays} plays)", flush=True)
                if log.result == "not_training" or not restart_match(adb, cfg, vision):
                    raise SystemExit("stopped: not a Training Camp match / could not restart safely")
            decided = [r for r in res if r in ("win", "loss", "draw")]
            wr = sum(r == "win" for r in decided) / max(len(decided), 1)
            stage = "rl" if "rl_" in str(path) else "bc"
            append(WINRATE, {"ckpt": str(path).replace("\\", "/").split("/")[-1], "epoch": ck.get("epoch", 0),
                             "stage": stage, "win_rate": wr, "matches": len(decided), "results": res})
            print(f"==> {path}: win rate {wr:.0%} over {len(decided)} decided matches")
    finally:
        adb.close()


if __name__ == "__main__":
    main()
