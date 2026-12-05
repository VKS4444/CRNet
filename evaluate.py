"""Measure win rate of checkpoints in live Training Camp matches -> runs/winrate.jsonl

  python evaluate.py --ckpts runs/ckpt/bc_epoch_001.pt runs/ckpt/bc_best.pt --matches 5
  python evaluate.py --every 5 --matches 3 --baseline   # untrained net (epoch 0) + every 5th BC epoch + best + rl_latest

Opens Training Camp by itself when no match is running. Every result row carries a Wilson 95%
interval, because a handful of live matches is a small sample.
"""
from __future__ import annotations

import argparse
import math

import torch

from crbot.adb import ADB
from crbot.agent import Agent, restart_match
from crbot.config import load_config
from crbot.model import CRNet, count_params, load_ckpt, read_ckpt
from crbot.runlog import CKPT_DIR, WINRATE, append
from crbot.vision import Vision

BASELINE = "untrained (seed 0)"


def wilson(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a win rate; (0, 1) when n == 0."""
    if n == 0:
        return 0.0, 1.0
    p = wins / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def pick_checkpoints(every: int) -> list[str]:
    bc = sorted(CKPT_DIR.glob("bc_epoch_*.pt"))
    out = [str(p) for i, p in enumerate(bc) if i == 0 or (i + 1) % every == 0 or p == bc[-1]]
    out += [str(p) for p in (CKPT_DIR / "bc_best.pt", CKPT_DIR / "rl_latest.pt") if p.exists()]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="*")
    ap.add_argument("--every", type=int, default=0)
    ap.add_argument("--matches", type=int, default=3)
    ap.add_argument("--baseline", action="store_true", help="also evaluate a freshly initialised CRNet (epoch 0)")
    args = ap.parse_args()

    ckpts = ([BASELINE] if args.baseline else []) + list(args.ckpts or [])
    if args.every:
        ckpts += pick_checkpoints(args.every)
    if not ckpts:
        raise SystemExit("No checkpoints given.")

    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adb, vision = ADB(cfg), Vision(cfg)
    try:
        if not vision.in_battle(adb.screenshot()) and not restart_match(adb, cfg, vision):
            raise SystemExit("could not open Training Camp safely")
        for path in ckpts:
            if path == BASELINE:
                torch.manual_seed(0)
                model, epoch, name = CRNet().to(device), 0, "untrained_seed0"
                print(f"baseline: blank CRNet, {count_params(model) / 1e6:.2f}M params", flush=True)
            else:
                model, epoch = load_ckpt(path, device), read_ckpt(path).get("epoch", 0)
                name = str(path).replace("\\", "/").split("/")[-1]
            agent = Agent(cfg, model, device, "greedy")
            res = []
            for _ in range(args.matches):
                log = agent.play_match(adb, vision, wait_start=180)
                res.append(log.result)
                print(f"{name}: {log.result} ({log.plays} plays)", flush=True)
                if log.result == "not_training" or not restart_match(adb, cfg, vision):
                    raise SystemExit("stopped: not a Training Camp match / could not restart safely")
            decided = [r for r in res if r in ("win", "loss", "draw")]
            wins = sum(r == "win" for r in decided)
            wr = wins / max(len(decided), 1)
            lo, hi = wilson(wins, len(decided))
            stage = "rl" if name.startswith("rl_") else "bc"
            append(WINRATE, {"ckpt": name, "epoch": epoch, "stage": stage, "win_rate": wr,
                             "ci95": [round(lo, 3), round(hi, 3)], "matches": len(decided), "results": res})
            print(f"==> {name}: win rate {wr:.0%} ({wins}/{len(decided)}, 95% CI {lo:.0%}-{hi:.0%})", flush=True)
    finally:
        adb.close()


if __name__ == "__main__":
    main()
