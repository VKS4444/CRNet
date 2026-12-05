"""Let a checkpoint play live in BlueStacks (Training Camp / Friendly Battle).

  python play.py --ckpt runs/ckpt/rl_latest.pt            # one match, you start it
  python play.py --ckpt runs/ckpt/bc_best.pt --matches 5 --auto-restart
"""
from __future__ import annotations

import argparse

import torch

from crbot.adb import ADB
from crbot.agent import Agent, restart_match
from crbot.config import load_config
from crbot.model import load_ckpt
from crbot.vision import Vision


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--matches", type=int, default=1)
    ap.add_argument("--auto-restart", action="store_true", help="tap restart_sequence between matches")
    ap.add_argument("--sample", action="store_true", help="sample actions instead of greedy")
    args = ap.parse_args()

    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = Agent(cfg, load_ckpt(args.ckpt, device), device, "sample" if args.sample else "greedy")
    adb, vision = ADB(cfg), Vision(cfg)
    print(f"Connected {cfg.device} {adb.width}x{adb.height}.", flush=True)
    try:
        if args.auto_restart and not vision.in_battle(adb.screenshot()):
            print("Opening a Training Camp match...", flush=True)
            if not restart_match(adb, cfg, vision):
                raise SystemExit("could not open Training Camp safely")
        else:
            print("Start a Training Camp match...", flush=True)
        for i in range(args.matches):
            log = agent.play_match(adb, vision, wait_start=300)
            print(f"match {i + 1}: result={log.result} plays={log.plays} duration={log.duration:.0f}s", flush=True)
            if log.result == "not_training":
                break
            if args.auto_restart and i + 1 < args.matches and not restart_match(adb, cfg, vision):
                print("could not open Training Camp safely; stopping")
                break
    finally:
        adb.close()


if __name__ == "__main__":
    main()
