"""Record YOUR matches in BlueStacks as imitation-learning data.

Play normally with the mouse (tap card -> tap tile, or drag card onto tile).
The recorder snapshots the screen at `decision_hz` and reads your touches from
the emulator's input device (`getevent`), then labels each tick with the card
+ tile you played (or WAIT).

  python record.py --probe     # click around: prints where your taps land (check touch_* flags)
  python record.py             # record matches until Ctrl+C
"""
from __future__ import annotations

import argparse
import re
import subprocess
import threading
import time

from crbot.adb import ADB
from crbot.config import GRID_W, load_config
from crbot.dataset import DATA_DIR, save_match
from crbot.model import WAIT
from crbot.vision import Vision, screen_to_slot, screen_to_tile

LINE = re.compile(r"(/dev/input/event\d+):\s+(\S+)\s+(\S+)\s+(\S+)")


class TouchReader(threading.Thread):
    """Turns raw `getevent -lt` output into gestures: (t_down, (x0,y0), (x1,y1)) normalised."""

    def __init__(self, cfg, adb_base):
        super().__init__(daemon=True)
        self.cfg, self.base = cfg, adb_base
        self.maxes = self._axis_max()
        self.gestures: list = []
        self.lock = threading.Lock()

    def _axis_max(self) -> dict:
        out = subprocess.run(self.base + ["shell", "getevent", "-lp"], capture_output=True, text=True).stdout
        maxes, dev = {}, None
        for line in out.splitlines():
            if line.startswith("add device"):
                dev = line.split(":")[-1].strip()
            m = re.search(r"(ABS_MT_POSITION_[XY]|ABS_[XY])\s*:.*max (\d+)", line)
            if m and dev:
                maxes[(dev, m.group(1)[-1])] = int(m.group(2))
        return maxes

    def _norm(self, dev, x, y):
        nx = x / max(self.maxes.get((dev, "X"), 1), 1)
        ny = y / max(self.maxes.get((dev, "Y"), 1), 1)
        if self.cfg.touch_swap_xy:
            nx, ny = ny, nx
        if self.cfg.touch_flip_x:
            nx = 1 - nx
        if self.cfg.touch_flip_y:
            ny = 1 - ny
        return nx, ny

    def run(self):
        p = subprocess.Popen(self.base + ["shell", "getevent", "-l"], stdout=subprocess.PIPE, text=True, bufsize=1)
        state = {}   # dev -> dict(x, y, down, start, t)
        for line in p.stdout:
            m = LINE.search(line)
            if not m:
                continue
            dev, _typ, code, val = m.groups()
            s = state.setdefault(dev, {"x": None, "y": None, "down": False, "start": None, "t": 0.0, "up": False})
            if code in ("ABS_MT_POSITION_X", "ABS_X"):
                s["x"] = int(val, 16)
            elif code in ("ABS_MT_POSITION_Y", "ABS_Y"):
                s["y"] = int(val, 16)
            elif code == "BTN_TOUCH":
                if val == "DOWN":
                    s["down"], s["start"], s["t"] = True, None, time.time()
                else:
                    s["up"] = True
            elif code == "ABS_MT_TRACKING_ID":
                if val == "ffffffff":
                    s["up"] = True
                elif not s["down"]:
                    s["down"], s["start"], s["t"] = True, None, time.time()
            elif code == "SYN_REPORT" and s["x"] is not None and s["y"] is not None:
                pos = self._norm(dev, s["x"], s["y"])
                if s["down"] and s["start"] is None:
                    s["start"] = pos
                if s["up"]:
                    if s["start"] is not None:
                        with self.lock:
                            self.gestures.append((s["t"], s["start"], pos))
                    s.update(down=False, up=False, start=None)

    def pop(self):
        with self.lock:
            g, self.gestures = self.gestures, []
        return g


def gestures_to_actions(cfg, gestures, pending):
    """-> list of (t, slot, tile_index). `pending` = [slot, t] carried across calls."""
    acts = []
    for t, (x0, y0), (x1, y1) in gestures:
        slot = screen_to_slot(cfg, x0, y0)
        if slot is not None:
            tile = screen_to_tile(cfg, x1, y1)
            if tile is not None:                       # drag & drop
                acts.append((t, slot, tile[1] * GRID_W + tile[0]))
                pending[:] = [None, 0]
            else:                                      # tap to select
                pending[:] = [slot, t]
            continue
        tile = screen_to_tile(cfg, x1, y1)
        if tile is not None and pending[0] is not None:
            acts.append((pending[1], pending[0], tile[1] * GRID_W + tile[0]))
            pending[:] = [None, 0]
    return acts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    adb = ADB(cfg)
    reader = TouchReader(cfg, adb.base)
    reader.start()
    vision = Vision(cfg)

    if args.probe:
        print("Click in BlueStacks; Ctrl+C to stop.")
        while True:
            for _t, a, b in reader.pop():
                print(f"down {a[0]:.3f},{a[1]:.3f}  up {b[0]:.3f},{b[1]:.3f}  slot={screen_to_slot(cfg, *a)} "
                      f"tile={screen_to_tile(cfg, *b)}")
            time.sleep(0.1)

    dt = 1.0 / cfg.decision_hz
    print(f"Screen {adb.width}x{adb.height}. Waiting for a match... (Ctrl+C to quit)")
    try:
        while True:
            while not vision.in_battle(adb.screenshot()):
                time.sleep(1)
            vision.reset()
            reader.pop()
            print("Match started - recording.")
            frames, cards, elixir, times, actions, pending = [], [], [], [], [], [None, 0]
            last_battle, result = time.time(), None
            while time.time() - last_battle < 4.0:
                t0 = time.time()
                img = adb.screenshot()
                if vision.in_battle(img):
                    last_battle = t0
                    frames.append(vision.arena_frame(img))
                    cards.append(vision.card_crops(img))
                    elixir.append(vision.elixir(img))
                    times.append(t0)
                else:
                    result = result or vision.match_result(img)
                actions += gestures_to_actions(cfg, reader.pop(), pending)
                time.sleep(max(0.0, dt - (time.time() - t0)))
            for _ in range(6):                          # give the result screen a moment
                result = result or vision.match_result(adb.screenshot())
                time.sleep(0.5)

            # label each tick with the action whose (selection) time falls right after it
            card, tile = [WAIT] * len(frames), [-1] * len(frames)
            for t, slot, tl in sorted(actions):
                i = max([k for k, tf in enumerate(times) if tf <= t] or [0])
                while i < len(frames) and card[i] != WAIT:
                    i += 1
                if i < len(frames):
                    card[i], tile[i] = slot, tl
            if result is None:
                ans = input("Result? [w]in / [l]oss / [d]raw / [enter]=unknown: ").strip().lower()
                result = {"w": "win", "l": "loss", "d": "draw"}.get(ans[:1])
            r = {"win": 1, "draw": 0, "loss": -1}.get(result, 2)
            path = DATA_DIR / f"{time.strftime('%Y%m%d_%H%M%S')}.npz"
            save_match(path, frames, cards, elixir, card, tile, r)
            print(f"Saved {path.name}: {len(frames)} ticks, {sum(c != WAIT for c in card)} plays, result={result}")
    except KeyboardInterrupt:
        pass
    finally:
        adb.close()


if __name__ == "__main__":
    main()
