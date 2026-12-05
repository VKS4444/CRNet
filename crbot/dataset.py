"""Match shards on disk + the PyTorch dataset used for imitation learning.

One shard per match:  data/matches/<timestamp>.npz
  frames  (N, 3, 128, 72) uint8   arena frame at each decision tick
  cards   (N, 4, 3, 40, 32) uint8
  elixir  (N,) float32
  card    (N,) int64     0-3 = slot played on this tick, 4 = WAIT
  tile    (N,) int64     row*18+col of the placement, -1 when WAIT
  result  ()   int64     1 win, 0 draw, -1 loss, 2 unknown
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import FRAME_STACK, GRID_W, WAIT
from .storage import DATA_DIR, save_match  # noqa: F401


def stack_frames(frames: np.ndarray, i: int) -> np.ndarray:
    """(3*FRAME_STACK, H, W): frame i then i-1, i-2 ... (clamped at 0), newest first."""
    return np.concatenate([frames[max(i - k, 0)] for k in range(FRAME_STACK)], 0)


class MatchDataset(Dataset):
    def __init__(self, files: list[Path], wait_keep: float = 0.25, augment: bool = True,
                 only_wins: bool = False, seed: int = 0, result_weight: dict | None = None):
        """result_weight: how often each tick is sampled by match outcome, e.g. {1: 3, 0: 1, -1: 0.5}
        (clone winning play more than losing play; fractional = keep that share)."""
        self.matches, self.index = [], []
        self.augment = augment
        rw = result_weight or {}
        rng = np.random.default_rng(seed)
        for f in files:
            d = dict(np.load(f))
            if only_wins and int(d["result"]) != 1:
                continue
            m = len(self.matches)
            self.matches.append(d)
            w = rw.get(int(d["result"]), 1.0)
            for i, c in enumerate(d["card"]):
                # most ticks are WAIT: keep a fraction so the model still learns patience
                if c != WAIT or rng.random() < wait_keep:
                    reps = int(w) + (rng.random() < w - int(w))
                    self.index += [(m, i)] * reps

    def __len__(self):
        return len(self.index)

    def n_actions(self) -> int:
        return sum(int(self.matches[m]["card"][i] != WAIT) for m, i in self.index)

    def __getitem__(self, k):
        m, i = self.index[k]
        d = self.matches[m]
        arena = stack_frames(d["frames"], i)
        cards = d["cards"][i]
        card, tile = int(d["card"][i]), int(d["tile"][i])
        if self.augment and np.random.rand() < 0.5:          # arena is left/right symmetric
            arena = arena[:, :, ::-1]
            if tile >= 0:
                r, c = divmod(tile, GRID_W)
                tile = r * GRID_W + (GRID_W - 1 - c)
        return (torch.from_numpy(np.ascontiguousarray(arena)), torch.from_numpy(cards),
                torch.tensor(float(d["elixir"][i])), torch.tensor(card), torch.tensor(tile))


def match_files(pattern: str = "*.npz") -> list[Path]:
    """pattern may list several globs separated by commas, e.g. "teacher2_*.npz,video_*.npz"."""
    return sorted({f for p in pattern.split(",") for f in DATA_DIR.glob(p.strip())})
