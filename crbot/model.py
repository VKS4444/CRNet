"""CRNet: a compact (~2M param) policy/value network, trained from random init.

Inputs
  arena  : (B, 9, 128, 72)  3 stacked RGB frames of the arena, newest first
  cards  : (B, 4, 3, 40, 32) the 4 hand cards (greyed-out = unaffordable, learnt visually)
  elixir : (B,)             0..10
Outputs
  card_logits  : (B, 5)          slot 0-3 or 4 = WAIT
  place_logits : (B, 4, 32, 18)  per-card placement heatmap over the 18x32 tile grid
  value        : (B,)            expected return (used by RL)

Arena 128x72 px is downsampled 4x by the stem to exactly the 32x18 tile grid,
so every spatial feature IS a tile; a small transformer then lets every tile
see the whole board (e.g. a push at the bridge vs. our king tower).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import FRAME_STACK, GRID_H, GRID_W, N_CARDS, WAIT  # noqa: F401


class ResBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(c)

    def forward(self, x):
        return F.relu(x + self.b2(self.c2(F.relu(self.b1(self.c1(x))))))


class CardEncoder(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 96, 3, 2, 1), nn.BatchNorm2d(96), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(96, d),
        )
        self.slot = nn.Parameter(torch.zeros(N_CARDS, d))

    def forward(self, cards):                     # (B,4,3,H,W) float
        b = cards.shape[0]
        e = self.net(cards.flatten(0, 1)).view(b, N_CARDS, -1)
        return e + self.slot


class CRNet(nn.Module):
    def __init__(self, c: int = 128, d: int = 128, n_res: int = 4, n_attn: int = 2):
        super().__init__()
        cin = 3 * FRAME_STACK
        self.stem = nn.Sequential(
            nn.Conv2d(cin, 64, 3, 2, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(),   # 64x36
            nn.Conv2d(64, c, 3, 2, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(),      # 32x18
        )
        self.res = nn.Sequential(*[ResBlock(c) for _ in range(n_res)])
        self.pos = nn.Parameter(torch.randn(1, GRID_H * GRID_W, c) * 0.02)
        layer = nn.TransformerEncoderLayer(c, 4, 2 * c, dropout=0.1, batch_first=True, norm_first=True)
        self.attn = nn.TransformerEncoder(layer, n_attn)

        self.cards = CardEncoder(d)
        self.elixir_emb = nn.Linear(11, 32)       # soft one-hot of elixir count

        g = c + 32
        self.glob = nn.Sequential(nn.Linear(g, 256), nn.ReLU())
        self.card_head = nn.Sequential(nn.Linear(256 + d, 128), nn.ReLU(), nn.Linear(128, 1))
        self.wait_head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1))
        self.value_head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1))
        # FiLM: card embedding modulates the board features before placement scoring
        self.film = nn.Linear(d, 2 * c)
        self.place = nn.Sequential(nn.Conv2d(c, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, 1, 1))

    @staticmethod
    def _elixir_onehot(elixir):
        idx = torch.arange(11, device=elixir.device, dtype=elixir.dtype)
        return F.relu(1 - (elixir[:, None] - idx).abs())   # linear interp between neighbours

    def forward(self, arena, cards, elixir):
        arena = arena.float() / 255.0
        cards = cards.float() / 255.0
        b = arena.shape[0]

        x = self.res(self.stem(arena))                               # (B,c,32,18)
        c = x.shape[1]
        t = self.attn(x.flatten(2).transpose(1, 2) + self.pos)       # (B,576,c)
        fmap = t.transpose(1, 2).reshape(b, c, GRID_H, GRID_W)

        e = self.cards(cards)                                        # (B,4,d)
        g = self.glob(torch.cat([t.mean(1), self.elixir_emb(self._elixir_onehot(elixir))], 1))  # (B,256)

        card_logits = torch.cat([
            self.card_head(torch.cat([g[:, None].expand(-1, N_CARDS, -1), e], -1)).squeeze(-1),
            self.wait_head(g),
        ], 1)                                                        # (B,5)

        gamma, beta = self.film(e).chunk(2, -1)                      # (B,4,c)
        f = fmap[:, None] * (1 + gamma[..., None, None]) + beta[..., None, None]
        place_logits = self.place(F.relu(f.flatten(0, 1))).view(b, N_CARDS, GRID_H, GRID_W)

        value = self.value_head(g).squeeze(-1)
        return card_logits, place_logits, value


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def save_ckpt(path, model, epoch: int, metrics: dict) -> None:
    """Save weights + plain-Python metadata only (no pickled objects), so loading can stay safe."""
    safe = {k: v for k, v in metrics.items() if isinstance(v, (int, float, str, bool, list, type(None)))}
    torch.save({"model": model.state_dict(), "epoch": int(epoch), "metrics": safe}, path)


def read_ckpt(path, device="cpu") -> dict:
    """The ONLY place checkpoints are deserialised. `weights_only=True` refuses arbitrary pickled
    objects, so a tampered .pt file cannot execute code on load."""
    from pathlib import Path
    p = Path(path)
    if p.suffix != ".pt" or not p.is_file():
        raise FileNotFoundError(f"not a checkpoint file: {p}")
    ck = torch.load(p, map_location=device, weights_only=True)
    if not isinstance(ck, dict) or "model" not in ck:
        raise ValueError(f"{p} is not a CRNet checkpoint")
    return ck


def load_ckpt(path, device="cpu") -> CRNet:
    m = CRNet().to(device)
    m.load_state_dict(read_ckpt(path, device)["model"])     # strict: architecture must match exactly
    return m
