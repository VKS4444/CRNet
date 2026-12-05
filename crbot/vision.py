"""Screen -> model observation, plus game-phase detection.

No pre-trained vision models: the network learns its own features from raw
(downsampled) pixels. This module only crops/resizes and reads two hand-coded
signals: the elixir count (pixel colour) and the end-of-match screen (templates
you capture yourself with calibrate.py).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import CARD_H, CARD_W, FRAME_STACK, GRID_H, GRID_W, OBS_H, OBS_W, ROOT, Config

TEMPLATE_DIR = ROOT / "templates"


def _crop(img: np.ndarray, box) -> np.ndarray:
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    return img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]


@dataclass
class Observation:
    arena: np.ndarray    # (FRAME_STACK*3, OBS_H, OBS_W) uint8
    cards: np.ndarray    # (4, 3, CARD_H, CARD_W) uint8
    elixir: float        # 0..10


class Vision:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.history: deque = deque(maxlen=FRAME_STACK)
        self.templates = {p.stem: cv2.imread(str(p)) for p in TEMPLATE_DIR.glob("*.png")} if TEMPLATE_DIR.exists() else {}

    # ---------------------------------------------------------- observation
    def arena_frame(self, img: np.ndarray) -> np.ndarray:
        a = cv2.resize(_crop(img, self.cfg.arena), (OBS_W, OBS_H), interpolation=cv2.INTER_AREA)
        return a.transpose(2, 0, 1)  # CHW

    def card_crops(self, img: np.ndarray) -> np.ndarray:
        cw, ch = self.cfg.card_size
        out = []
        for cx, cy in self.cfg.card_slots:
            c = _crop(img, [cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2])
            out.append(cv2.resize(c, (CARD_W, CARD_H), interpolation=cv2.INTER_AREA).transpose(2, 0, 1))
        return np.stack(out)

    def elixir(self, img: np.ndarray) -> float:
        bar = _crop(img, self.cfg.elixir_bar).astype(np.int16)
        r, g, b = bar[..., 0], bar[..., 1], bar[..., 2]
        magenta = (r > 140) & (b > 140) & (g < 110)            # filled elixir is pink/purple
        filled_cols = np.flatnonzero(magenta.mean(axis=0) > 0.4)
        if filled_cols.size == 0:
            return 0.0
        # rightmost filled column (robust to the elixir digit drawn over the bar's left end)
        return float(np.round((filled_cols[-1] + 1) / magenta.shape[1] * 10, 1))

    def observe(self, img: np.ndarray) -> Observation:
        frame = self.arena_frame(img)
        if not self.history:
            for _ in range(FRAME_STACK):
                self.history.append(frame)
        else:
            self.history.append(frame)
        arena = np.concatenate(list(self.history)[::-1], axis=0)   # newest first
        return Observation(arena, self.card_crops(img), self.elixir(img))

    def reset(self) -> None:
        self.history.clear()

    # --------------------------------------------------------- game phase
    def in_battle(self, img: np.ndarray) -> bool:
        """The solid blue card-hand panel + an elixir bar (pink or empty-blue) only exist mid-match."""
        p = _crop(img, self.cfg.hand_panel).astype(np.int16)
        panel = ((p[..., 2] > 120) & (p[..., 0] < 60) & (p[..., 1] > 50) & (p[..., 1] < 150)).mean() > 0.6
        bar = _crop(img, self.cfg.elixir_bar).astype(np.int16)
        r, g, b = bar[..., 0], bar[..., 1], bar[..., 2]
        filled = (r > 60) & (b > 60) & (g < 130) & (np.abs(r - b) < 70)     # pink fill + its dark dividers
        empty = (b > 90) & (r < 90)
        return bool(panel and (filled | empty).mean() > 0.5)

    def has(self, img: np.ndarray, name: str, thresh: float = 0.75) -> bool:
        """Is template `name` (templates/<name>.png, captured at stream resolution) on screen?"""
        tpl = self.templates.get(name)
        if tpl is None:
            raise FileNotFoundError(f"templates/{name}.png missing - capture it with calibrate.py --template {name}")
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        if tpl.shape[0] > bgr.shape[0] or tpl.shape[1] > bgr.shape[1]:
            return False
        return cv2.matchTemplate(bgr, tpl, cv2.TM_CCOEFF_NORMED).max() > thresh

    @staticmethod
    def _pink(a: np.ndarray) -> np.ndarray:
        a = a.astype(np.int16)
        return ((a[..., 0] > 190) & (a[..., 1] < 130) & (a[..., 2] > 110)).astype(np.float32)

    def is_training_opponent(self, img: np.ndarray, thresh: float = 0.6) -> bool:
        """SAFETY GATE: the opponent's (pink) name starts with 'Trainer' -> Training Camp bot.

        Compares the shape of the pink name text, not the background, so it works in every arena.
        Real players' names never pass, and the agents refuse to act in those matches.
        """
        tpl = self.templates.get("trainer_tag")
        if tpl is None:
            raise FileNotFoundError("templates/trainer_tag.png missing")
        h, w = img.shape[:2]
        region = self._pink(img[: int(0.06 * h), : int(0.6 * w)])
        t = self._pink(cv2.cvtColor(tpl, cv2.COLOR_BGR2RGB))
        if region.sum() < 0.3 * t.sum():
            return False
        return float(cv2.matchTemplate(region, t, cv2.TM_CCOEFF_NORMED).max()) > thresh

    def match_result(self, img: np.ndarray, thresh: float = 0.80) -> str | None:
        """'win' / 'loss' / 'draw' if the matching result template is on screen.

        Capture templates with: python calibrate.py --template win  (on a victory screen) etc.
        """
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        tpl = self.templates.get("winner")
        if tpl is not None and tpl.shape[0] <= bgr.shape[0] and tpl.shape[1] <= bgr.shape[1]:
            # "Winner!" is drawn above the winning player's banner: ours is the lower one
            res = cv2.matchTemplate(bgr, tpl, cv2.TM_CCOEFF_NORMED)
            _, score, _, loc = cv2.minMaxLoc(res)
            if score > thresh:
                y = (loc[1] + tpl.shape[0] / 2) / bgr.shape[0]
                return "win" if y > self.cfg.winner_split_y else "loss"
            ok = self.templates.get("ok_button")
            if ok is not None and cv2.matchTemplate(bgr, ok, cv2.TM_CCOEFF_NORMED).max() > thresh:
                return "draw"                                # results screen without any "Winner!"
        best, best_name = thresh, None
        for name, tpl in self.templates.items():
            if name not in ("win", "loss", "draw") or tpl is None:
                continue
            if tpl.shape[0] > bgr.shape[0] or tpl.shape[1] > bgr.shape[1]:
                continue
            score = cv2.matchTemplate(bgr, tpl, cv2.TM_CCOEFF_NORMED).max()
            if score > best:
                best, best_name = score, name
        return best_name


# ------------------------------------------------------------- tile mapping
def tile_to_screen(cfg: Config, col: int, row: int) -> tuple[float, float]:
    x0, y0, x1, y1 = cfg.arena
    return x0 + (col + 0.5) / GRID_W * (x1 - x0), y0 + (row + 0.5) / GRID_H * (y1 - y0)


def screen_to_tile(cfg: Config, nx: float, ny: float) -> tuple[int, int] | None:
    x0, y0, x1, y1 = cfg.arena
    if not (x0 <= nx < x1 and y0 <= ny < y1):
        return None
    return int((nx - x0) / (x1 - x0) * GRID_W), int((ny - y0) / (y1 - y0) * GRID_H)


def screen_to_slot(cfg: Config, nx: float, ny: float) -> int | None:
    cw, ch = cfg.card_size
    for i, (cx, cy) in enumerate(cfg.card_slots):
        if abs(nx - cx) <= cw / 2 and abs(ny - cy) <= ch / 2:
            return i
    return None
