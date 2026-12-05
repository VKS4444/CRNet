"""Tower HP from the health bars (normalised boxes measured on BlueStacks 900x1600 / stream 450x800).

Gives (a) the real match result at time-out (crowns = destroyed princess towers)
and (b) a dense RL reward: enemy HP lost minus our HP lost, every tick.
King bars are hidden while a king is untouched, so a missing king bar reads 1.0.
"""
from __future__ import annotations

import numpy as np

# name: (x0, y0, x1, y1, colour)
BARS = {
    "enemy_left": (0.200, 0.148, 0.309, 0.155, "red"),
    "enemy_right": (0.724, 0.148, 0.833, 0.155, "red"),
    "enemy_king": (0.455, 0.028, 0.600, 0.040, "red"),
    "our_left": (0.202, 0.618, 0.309, 0.630, "blue"),
    "our_right": (0.724, 0.618, 0.833, 0.630, "blue"),
    "our_king": (0.455, 0.750, 0.600, 0.764, "blue"),
}


def _mask(a: np.ndarray, colour: str) -> np.ndarray:
    a = a.astype(np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    if colour == "red":
        return (r > 170) & (g < 110) & (b < 140)
    return (b > 170) & (r < 130) & (g > 100)


def deploy_overlay(img: np.ndarray) -> bool:
    """True while a card is selected: the game tints the enemy half red/orange ("can't deploy here")."""
    h, w = img.shape[:2]
    patch = img[int(0.30 * h):int(0.38 * h), int(0.35 * w):int(0.65 * w)].astype(np.float32)   # enemy-half grass
    r, g = patch[..., 0].mean(), patch[..., 1].mean()
    return r > g                                         # grass is green (g > r); the tint flips that


def tower_hp(img: np.ndarray) -> dict[str, float]:
    """Fraction 0..1 of each tower's bar that is still coloured."""
    h, w = img.shape[:2]
    out = {}
    for name, (x0, y0, x1, y1, col) in BARS.items():
        crop = img[int(y0 * h):max(int(y1 * h), int(y0 * h) + 1), int(x0 * w):int(x1 * w)]
        frac = float(_mask(crop, col).any(axis=0).mean()) if crop.size else 0.0
        if name.endswith("king"):
            frac = 1.0      # king bars overlap the tower art; a fallen king ends the match (banner catches it)
        out[name] = frac
    return out


class TowerTracker:
    """Smooths per-frame readings (a troop or spell can briefly cover a bar) and keeps 'destroyed' sticky."""

    GONE_TICKS = 6                                       # bar missing for 3 s (at 2 Hz) = destroyed

    def __init__(self):
        self.hp = {k: 1.0 for k in BARS}
        self.gone = {k: 0 for k in BARS}
        self.recent = {k: [] for k in BARS}

    def update(self, img: np.ndarray) -> dict[str, float]:
        if deploy_overlay(img):
            return dict(self.hp)                         # red no-deploy tint: bars unreadable this tick
        cur = tower_hp(img)
        for k, raw in cur.items():
            if self.hp[k] == 0.0:
                continue                                 # destroyed stays destroyed
            self.recent[k] = (self.recent[k] + [raw])[-5:]
            v = float(np.median(self.recent[k]))         # labels / troops cover a bar for a frame or two
            if v < 0.02 and k.endswith(("left", "right")):
                self.gone[k] += 1
                if self.gone[k] >= self.GONE_TICKS:
                    self.hp[k] = 0.0
                continue
            self.gone[k] = 0
            self.hp[k] = min(self.hp[k], v)              # HP only goes down
        return dict(self.hp)

    def crowns(self) -> tuple[int, int]:
        ours = sum(self.hp[k] == 0.0 for k in ("enemy_left", "enemy_right"))
        theirs = sum(self.hp[k] == 0.0 for k in ("our_left", "our_right"))
        return ours, theirs

    def result(self) -> str:
        ours, theirs = self.crowns()
        if ours != theirs:
            return "win" if ours > theirs else "loss"
        return "draw"

    def reward_delta(self, prev: dict, cur: dict) -> float:
        dealt = sum(prev[k] - cur[k] for k in ("enemy_left", "enemy_right")) + 2 * (prev["enemy_king"] - cur["enemy_king"])
        taken = sum(prev[k] - cur[k] for k in ("our_left", "our_right")) + 2 * (prev["our_king"] - cur["our_king"])
        return float(dealt - taken)
