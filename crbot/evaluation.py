"""Offline, reproducible evaluation on held-out matches (no emulator needed).

The held-out split is the exact one train_bc.py validates on (same seed, same shuffle), so every
checkpoint, the untrained network and a uniform-random policy are scored on the same unseen ticks.
"""
from __future__ import annotations

import random
from collections.abc import Callable
from pathlib import Path

import torch

from .config import GRID_H, GRID_W, N_CARDS, WAIT
from .dataset import match_files

N_TILES = GRID_H * GRID_W
Predictor = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


def heldout_split(pattern: str, val_frac: float = 0.15, seed: int = 0) -> tuple[list[Path], list[Path]]:
    """(train_files, heldout_files), identical to the split train_bc.py uses."""
    files = match_files(pattern)
    random.Random(seed).shuffle(files)
    n_val = max(1, int(len(files) * val_frac))
    return files[n_val:], files[:n_val]


def model_predictor(model: torch.nn.Module, device) -> Predictor:
    """card logits (B, 5) and, for each sample, the placement scores of every card (B, 4, 576)."""
    @torch.inference_mode()
    def predict(arena, cards, elixir):
        cl, pl, _ = model(arena.to(device), cards.to(device), elixir.to(device))
        return cl.float().cpu(), pl.float().flatten(2).cpu()
    return predict


def random_predictor(seed: int = 0) -> Predictor:
    """A uniform-random policy: random card choice and random tile ranking."""
    g = torch.Generator().manual_seed(seed)

    def predict(arena, cards, elixir):
        b = arena.shape[0]
        return torch.rand(b, N_CARDS + 1, generator=g), torch.rand(b, N_CARDS, N_TILES, generator=g)
    return predict


def score(predict: Predictor, loader) -> dict:
    """Agreement with the demonstrated action on held-out ticks.

    card_acc     right choice among play-slot-1..4 / WAIT, over all ticks
    play_acc     right slot when a card was actually played
    tile_top1/5  the demonstrated tile is the model's best / in its 5 best (for the card that was played)
    tile_err     grid distance (tiles) between the model's best tile and the demonstrated one
    near2        share of plays placed within 2 tiles of the demonstration
    """
    n = n_play = 0
    tot = dict.fromkeys(("card_acc", "play_acc", "tile_top1", "tile_top5", "tile_err", "near2"), 0.0)
    for arena, cards, elixir, card, tile in loader:
        cl, pl = predict(arena, cards, elixir)
        n += card.shape[0]
        tot["card_acc"] += (cl.argmax(1) == card).sum().item()
        play = card != WAIT
        k = int(play.sum())
        if not k:
            continue
        n_play += k
        tot["play_acc"] += (cl[play, :N_CARDS].argmax(1) == card[play]).sum().item()
        scores = pl[play, card[play]]                                  # (k, 576) for the played card
        top5 = scores.topk(5, 1).indices
        t = tile[play]
        tot["tile_top1"] += (top5[:, 0] == t).sum().item()
        tot["tile_top5"] += (top5 == t[:, None]).any(1).sum().item()
        d = torch.sqrt(((top5[:, 0] // GRID_W - t // GRID_W) ** 2 + (top5[:, 0] % GRID_W - t % GRID_W) ** 2).float())
        tot["tile_err"] += d.sum().item()
        tot["near2"] += (d <= 2).sum().item()
    out = {"ticks": n, "plays": n_play, "card_acc": tot["card_acc"] / max(n, 1)}
    for key in ("play_acc", "tile_top1", "tile_top5", "tile_err", "near2"):
        out[key] = tot[key] / max(n_play, 1)
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}
