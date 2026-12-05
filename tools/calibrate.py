"""Check / tune the screen layout in config.json against your BlueStacks screen.

  python tools/calibrate.py                     # screenshot -> calib/overlay.png with every region drawn
  python tools/calibrate.py --image shot.png    # same, from a saved screenshot (no emulator needed)
  python tools/calibrate.py --template win --box 0.10 0.55 0.90 0.65
        # on the VICTORY screen: crop that region into templates/win.png (also: loss, draw)

Open calib/overlay.png: green = arena + 18x32 tile grid, yellow = card slots,
magenta = elixir bar (with the elixir value read from it). Edit config.json
until the boxes sit on the right things, then re-run.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))   # run from tools/: make crbot importable

import argparse

import cv2

from crbot.config import GRID_H, GRID_W, ROOT, load_config
from crbot.vision import TEMPLATE_DIR, Vision


def px(img, nx, ny):
    return int(nx * img.shape[1]), int(ny * img.shape[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--template", help="template name, e.g. winner, ok_button, tc_dialog, trainer_tag")
    ap.add_argument("--box", nargs=4, type=float)
    args = ap.parse_args()
    cfg = load_config()

    if args.image:
        img = cv2.cvtColor(cv2.imread(args.image), cv2.COLOR_BGR2RGB)
    else:
        from crbot.adb import ADB
        adb = ADB(cfg)
        img = adb.screenshot()
        adb.close()
    out_dir = ROOT / "calib"
    out_dir.mkdir(exist_ok=True)
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out_dir / "screen.png"), bgr)

    if args.template:
        if not args.box:
            raise SystemExit("--template needs --box x0 y0 x1 y1 (normalised)")
        x0, y0 = px(img, *args.box[:2]); x1, y1 = px(img, *args.box[2:])
        TEMPLATE_DIR.mkdir(exist_ok=True)
        cv2.imwrite(str(TEMPLATE_DIR / f"{args.template}.png"), bgr[y0:y1, x0:x1])
        print(f"saved templates/{args.template}.png ({x1 - x0}x{y1 - y0})")
        return

    v = Vision(cfg)
    ov = bgr.copy()
    ax0, ay0, ax1, ay1 = cfg.arena
    for c in range(GRID_W + 1):
        x = ax0 + c / GRID_W * (ax1 - ax0)
        cv2.line(ov, px(img, x, ay0), px(img, x, ay1), (0, 255, 0), 1)
    for r in range(GRID_H + 1):
        y = ay0 + r / GRID_H * (ay1 - ay0)
        cv2.line(ov, px(img, ax0, y), px(img, ax1, y), (0, 255, 0) if r not in (15, 17) else (0, 0, 255), 1)
    cw, ch = cfg.card_size
    for i, (cx, cy) in enumerate(cfg.card_slots):
        cv2.rectangle(ov, px(img, cx - cw / 2, cy - ch / 2), px(img, cx + cw / 2, cy + ch / 2), (0, 255, 255), 2)
        cv2.putText(ov, str(i), px(img, cx - 0.01, cy), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    ex0, ey0, ex1, ey1 = cfg.elixir_bar
    cv2.rectangle(ov, px(img, ex0, ey0), px(img, ex1, ey1), (255, 0, 255), 2)
    cv2.putText(ov, f"elixir={v.elixir(img)} in_battle={v.in_battle(img)} result={v.match_result(img)}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imwrite(str(out_dir / "overlay.png"), ov)
    print(f"screen {img.shape[1]}x{img.shape[0]} | elixir {v.elixir(img)} | in_battle {v.in_battle(img)}")
    print(f"wrote {out_dir / 'overlay.png'}  (river rows 15-16 are outlined in red)")


if __name__ == "__main__":
    main()
