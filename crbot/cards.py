"""Which card is in each hand slot (used by the scripted teacher only, never by CRNet).

Nearest reference by correlation of grey, contrast-normalised thumbnails, so a
greyed-out (unaffordable) card is still recognised. References live in
templates/cards/<name>.npy (one CHW crop each, picked from recorded matches).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import ROOT

REF_DIR = ROOT / "templates" / "cards"


@dataclass(frozen=True)
class Card:
    name: str
    cost: int
    role: str          # tank | mini_tank | dps | air | swarm_spell | big_spell | ranged


DECK = {
    "giant": Card("giant", 5, "tank"),
    "knight": Card("knight", 3, "mini_tank"),
    "mini_pekka": Card("mini_pekka", 4, "dps"),
    "musketeer": Card("musketeer", 4, "ranged"),
    "archers": Card("archers", 3, "ranged"),
    "minions": Card("minions", 3, "air"),
    "arrows": Card("arrows", 3, "swarm_spell"),
    "fireball": Card("fireball", 4, "big_spell"),
}


def _feat(crop_chw: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(np.ascontiguousarray(crop_chw.transpose(1, 2, 0)), cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (16, 20), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    return (g - g.mean()) / (g.std() + 1e-6)


class CardReader:
    def __init__(self):
        self.names, refs = [], []
        for p in sorted(REF_DIR.glob("*.npy")):
            self.names.append(p.stem)
            refs.append(_feat(np.load(p)))
        if not refs:
            raise FileNotFoundError(f"no card references in {REF_DIR}")
        self.refs = np.stack(refs)

    def read(self, cards: np.ndarray, min_corr: float = 0.45) -> list[str | None]:
        """cards (4,3,H,W) -> names per slot ('empty' while a card is cycling in, None if unsure)."""
        out = []
        for c in cards:
            corr = self.refs @ _feat(c) / self.refs.shape[1]
            k = int(np.argmax(corr))
            out.append(self.names[k] if corr[k] >= min_corr else None)
        return out
