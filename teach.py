"""Play matches with the scripted teacher and save them as imitation data.

  python teach.py --matches 20 --auto-restart
  python teach.py --matches 1 --debug-frames      # also dump a full screenshot every 5 s to calib/debug/
"""
from __future__ import annotations

import argparse
import time

import cv2
import numpy as np

from crbot.adb import ADB
from crbot.agent import publish_live
from crbot.config import GRID_H, GRID_W, ROOT, WAIT, load_config
from crbot.storage import DATA_DIR, confirm_training, restart_match, save_match, sit_out
from crbot.teacher import Teacher
from crbot.vision import Vision, tile_to_screen

TOWER_KEYS = ("enemy_left", "enemy_right", "enemy_king", "our_left", "our_right", "our_king")


def play_one(adb, vision, teacher, cfg, wait_start=300, debug=False):
    t_end = time.time() + wait_start
    while not vision.in_battle(adb.screenshot()):
        if time.time() > t_end:
            return None
        time.sleep(0.5)
    if not confirm_training(adb, vision):
        print('!! opponent is not a Training Camp "Trainer" - refusing to play this match', flush=True)
        sit_out(adb, vision)
        return "not_training"
    teacher.reset()
    t_start, heat = time.time(), np.zeros((GRID_H, GRID_W))
    frames, cards, elixir, card, tile, hp = [], [], [], [], [], []
    dt, last_battle, result, last_dbg = 1.0 / cfg.decision_hz, time.time(), None, 0.0
    dbg_dir = ROOT / "calib" / "debug"
    if debug:
        dbg_dir.mkdir(parents=True, exist_ok=True)
    while True:
        t0 = time.time()
        img = adb.screenshot()
        if not vision.in_battle(img):
            result = vision.match_result(img)
            if result or t0 - last_battle > 8:
                break
            time.sleep(0.3)
            continue
        last_battle = t0
        f, c, e = vision.arena_frame(img), vision.card_crops(img), vision.elixir(img)
        slot, tl = teacher.act(img, c, e)
        if slot != WAIT:
            r0, c0 = divmod(tl, GRID_W)
            yy, xx = np.mgrid[0:GRID_H, 0:GRID_W]
            heat = np.exp(-((yy - r0) ** 2 + (xx - c0) ** 2) / 4.0)       # teacher's chosen tile
        probs = np.eye(WAIT + 1)[slot]
        publish_live(img, cfg, e, probs, slot, tl, heat, 0.0, time.time() - t_start, mode="teacher")
        if slot != WAIT:
            r, col = divmod(tl, GRID_W)
            adb.play_card(tuple(cfg.card_slots[slot]), tile_to_screen(cfg, col, r))
        if debug and t0 - last_dbg > 5:
            last_dbg = t0
            cv2.imwrite(str(dbg_dir / f"{int(t0 - t_start):03d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            print(f"  t={int(t0 - t_start)} elixir={e} hand={teacher.reader.read(c)} enemies={teacher.enemies} "
                  f"hp={ {k: round(v, 2) for k, v in teacher.hp.items()} }", flush=True)
        frames.append(f); cards.append(c); elixir.append(e); card.append(slot); tile.append(tl)
        hp.append([teacher.hp[k] for k in TOWER_KEYS])
        time.sleep(max(0.0, dt - (time.time() - t0)))
    for _ in range(12):
        if result:
            break
        time.sleep(0.5)
        result = vision.match_result(adb.screenshot())
    if result not in ("win", "loss"):
        result = teacher.towers.result()             # banner unreadable: count crowns from the towers
    return frames, cards, elixir, card, tile, hp, result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=1)
    ap.add_argument("--auto-restart", action="store_true")
    ap.add_argument("--debug-frames", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    adb, vision, teacher = ADB(cfg), Vision(cfg), Teacher(cfg)
    wins = losses = 0
    try:
        if args.auto_restart and not vision.in_battle(adb.screenshot()) and not restart_match(adb, cfg, vision):
            raise SystemExit("could not open Training Camp safely")
        for i in range(args.matches):
            out = play_one(adb, vision, teacher, cfg, debug=args.debug_frames)
            if out is None or out == "not_training":
                print("no Training Camp match; stopping", flush=True)
                break
            frames, cards, elixir, card, tile, hp, result = out
            r = {"win": 1, "draw": 0, "loss": -1}.get(result, 2)
            wins += result == "win"; losses += result == "loss"
            path = DATA_DIR / f"teacher2_{time.strftime('%Y%m%d_%H%M%S')}.npz"
            save_match(path, frames, cards, elixir, card, tile, r, hp=np.asarray(hp, np.float32))
            print(f"match {i + 1}: {len(frames)} ticks, {sum(c != WAIT for c in card)} plays, result={result}, "
                  f"crowns(us,them)={teacher.towers.crowns()} | running W-L {wins}-{losses} -> {path.name}", flush=True)
            if args.auto_restart and i + 1 < args.matches:
                if not restart_match(adb, cfg, vision):
                    print("could not open Training Camp safely; stopping")
                    break
    finally:
        adb.close()


if __name__ == "__main__":
    main()
