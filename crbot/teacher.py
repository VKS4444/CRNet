"""Scripted teacher v2: a card-aware Giant-beatdown player that generates demonstrations.

CRNet never sees these rules, only the (screen, action) pairs this teacher
produces; it starts from random weights and RL later improves on the teacher.

Perception (hand-written, deliberately simple):
* enemy units  = bright-red level badges / HP bars on the arena (ours are blue)
* our hand     = CardReader (nearest reference crop), affordability = card colour
* towers       = TowerTracker (HP bars)

Game plan (standard beginner Giant-deck advice: patience, positive elixir
trades, Giant from behind the king tower, support behind the tank, spells on groups):
1. DEFEND, once enemies have crossed the river (or are about to while we're
   flush): swarm -> Arrows; tank -> Mini P.E.K.K.A in front of it; otherwise a
   Knight in the centre to pull the push between both princess towers; ranged
   troops (Musketeer/Archers) behind the tower that is under attack.
2. FINISH: Fireball an enemy princess tower that is below 25 %.
3. ATTACK when nothing is coming and elixir is high: Giant behind the king
   tower on the weaker enemy lane, then Musketeer/Archers/Minions behind it
   as it reaches the bridge.
4. Never leak: at ~10 elixir, cycle the cheapest troop at the back.
"""
from __future__ import annotations

import random
import time

import cv2
import numpy as np

from .cards import DECK, CardReader
from .config import GRID_H, GRID_W, WAIT
from .towers import TowerTracker, deploy_overlay

RIVER_ROWS = (15, 16)
OUR_SIDE = 17


class Teacher:
    def __init__(self, cfg, seed: int | None = None):
        self.cfg = cfg
        self.rng = random.Random(seed)
        self.reader = CardReader()
        self.reset()

    def reset(self):
        self.towers = TowerTracker()
        self.hp = dict(self.towers.hp)
        self.last_play = 0.0
        self.giant_t, self.giant_lane = None, 0
        self.supported = False
        self.enemies: list = []

    # ------------------------------------------------------------ perception
    def find_enemies(self, img: np.ndarray) -> list[tuple[int, int, int]]:
        """-> [(col, row, n_pixels)] of red badge/bar blobs on the arena (rows >= 8)."""
        x0, y0, x1, y1 = self.cfg.arena
        h, w = img.shape[:2]
        a = img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)].astype(np.int16)
        r, g, b = a[..., 0], a[..., 1], a[..., 2]
        red = ((r > 170) & (g < 70) & (b < 90)).astype(np.uint8)
        n, _, stats, cent = cv2.connectedComponentsWithStats(red, connectivity=8)
        ah, aw = red.shape
        out = []
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < 6:
                continue
            col = int(cent[i][0] / aw * GRID_W)
            row = int(cent[i][1] / ah * GRID_H) + 1            # badge floats ~1 tile above the unit
            if row >= 8:                                        # skip enemy tower bars / king area
                out.append((min(col, GRID_W - 1), min(row, GRID_H - 1), int(stats[i, cv2.CC_STAT_AREA])))
        return out

    # ---------------------------------------------------------------- policy
    def act(self, img: np.ndarray, cards: np.ndarray, elixir: float) -> tuple[int, int]:
        """img: full RGB screen; cards: (4,3,H,W) crops. -> (slot or WAIT, tile index or -1)."""
        self.hp = self.towers.update(img)
        if deploy_overlay(img):                                 # a card is mid-drag/selected: the red
            return WAIT, -1                                     # tint would read as enemies everywhere
        self.enemies = self.find_enemies(img)
        now = time.time()
        if now - self.last_play < 1.0:                          # let the last play register
            return WAIT, -1
        hand = self.reader.read(cards)
        sat = [(c.astype(np.float32).max(0) - c.astype(np.float32).min(0)).mean() for c in cards]
        ok = {n: i for i, (n, s) in enumerate(zip(hand, sat)) if n in DECK and s > 45 and DECK[n].cost <= elixir + 0.1}

        def play(name, col, row):
            self.last_play = now
            if name == "giant":
                self.giant_t, self.supported = now, False
            col = int(np.clip(col, 0, GRID_W - 1))
            row = int(np.clip(row, 0, GRID_H - 1))
            return ok[name], row * GRID_W + col

        # ---- 1. defend --------------------------------------------------
        ours = [e for e in self.enemies if e[1] >= RIVER_ROWS[0] - 1]
        crossed = [e for e in ours if e[1] >= OUR_SIDE]
        if crossed or (ours and elixir >= 8):
            grp = crossed or ours
            lane_left = np.mean([e[0] for e in grp]) < GRID_W / 2
            lane = [e for e in grp if (e[0] < GRID_W / 2) == lane_left]
            c = float(np.mean([e[0] for e in lane])); r = float(max(e[1] for e in lane))
            n = len(lane)
            big = max(e[2] for e in lane) >= 20                 # badge + HP bar blob of a tank (Giant ~22-28 px)
            if n >= 3 and "arrows" in ok:
                return play("arrows", round(c), round(np.mean([e[1] for e in lane])))
            if n >= 4 and "fireball" in ok:
                return play("fireball", round(c), round(np.mean([e[1] for e in lane])))
            toward_centre = 1 if lane_left else -1
            if big and "mini_pekka" in ok:
                return play("mini_pekka", round(c) + toward_centre, r + 3)
            if "knight" in ok:                                  # centre pull: both towers shoot it
                return play("knight", 8 if lane_left else 9, max(r + 3, 21))
            if "mini_pekka" in ok:
                return play("mini_pekka", round(c) + toward_centre, r + 3)
            for name in ("musketeer", "archers"):
                if name in ok:                                  # behind the tower under attack
                    return play(name, 4 if lane_left else 13, 27)
            if "minions" in ok:
                return play("minions", round(c), r + 3)
            if crossed and r >= 24 and "giant" in ok and elixir >= 9:
                return play("giant", 8 if lane_left else 9, r + 2)   # emergency body block
            return WAIT, -1

        # ---- 2. finish a weak tower ---------------------------------------
        for side, col in (("enemy_left", 3), ("enemy_right", 14)):
            if 0 < self.hp[side] < 0.25 and "fireball" in ok:
                return play("fireball", col, 6)

        # ---- 3. support an ongoing Giant push --------------------------------
        if self.giant_t and not self.supported and 9 <= now - self.giant_t <= 22:
            lane_col = 3 if self.giant_lane == 0 else 14
            for name in ("musketeer", "archers", "minions"):
                if name in ok:
                    self.supported = True
                    return play(name, lane_col, 20)

        # ---- 4. start a push / avoid leaking --------------------------------
        if "giant" in ok and elixir >= 8.5:
            el, er = self.hp["enemy_left"], self.hp["enemy_right"]
            self.giant_lane = 0 if (el < er or (el == er and self.rng.random() < 0.5)) else 1
            return play("giant", 7 if self.giant_lane == 0 else 10, 30)
        if elixir >= 9.6:
            for name in ("archers", "knight", "musketeer", "minions", "mini_pekka"):
                if name in ok:
                    return play(name, self.rng.choice([7, 10]), 30)
        return WAIT, -1
