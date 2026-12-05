"""Debug: crop the game out of a video frame, resize to 450x800, draw the config regions on it."""
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))   # run from tools/: make crbot importable
import sys

import cv2
import numpy as np

from crbot.config import load_config


def game_box(frame_bgr: np.ndarray) -> tuple[int, int]:
    """x range of the (non-black) portrait game inside a pillarboxed landscape frame."""
    col = frame_bgr.astype(np.int16).max(axis=(0, 2))
    xs = np.where(col > 40)[0]
    return int(xs[0]), int(xs[-1]) + 1


def to_screen(frame_bgr, box):
    x0, x1 = box
    return cv2.resize(frame_bgr[:, x0:x1], (450, 800), interpolation=cv2.INTER_CUBIC)


if __name__ == "__main__":
    cfg = load_config()
    img = cv2.imread(sys.argv[1])
    box = game_box(img)
    s = to_screen(img, box)
    h, w = s.shape[:2]
    R = lambda b, c: cv2.rectangle(s, (int(b[0] * w), int(b[1] * h)), (int(b[2] * w), int(b[3] * h)), c, 1)
    R(cfg.arena, (0, 255, 0)); R(cfg.elixir_bar, (255, 0, 255)); R(cfg.hand_panel, (0, 255, 255))
    cw, ch = cfg.card_size
    for (cx, cy) in cfg.card_slots:
        R((cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2), (255, 255, 0))
    cv2.imwrite(sys.argv[2], s)
    print("game box", box)
