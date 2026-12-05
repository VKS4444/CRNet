"""Low-latency batch-1 inference for live play.

CRNet is small, so on a GPU one forward pass is dominated by ~60 kernel launches, not by maths
(about 16 ms eager on an RTX 4050 laptop). On CUDA we record the whole forward pass once as a
CUDA Graph and replay it: the same kernels in one launch, about 1.5 ms. On CPU it runs eagerly.

Weights are read from the model's own parameter storage on every replay, so in-place optimiser
updates (PPO) are picked up without re-capturing.
"""
from __future__ import annotations

import numpy as np
import torch

from .config import CARD_H, CARD_W, FRAME_STACK, N_CARDS, OBS_H, OBS_W


class FastPolicy:
    def __init__(self, model: torch.nn.Module, device, use_graph: bool | None = None):
        self.model, self.device = model.eval(), torch.device(device)
        self.graph = None
        if use_graph is None:
            use_graph = self.device.type == "cuda"
        if use_graph:
            self._capture()

    def _inputs(self):
        return (torch.zeros(1, 3 * FRAME_STACK, OBS_H, OBS_W, dtype=torch.uint8, device=self.device),
                torch.zeros(1, N_CARDS, 3, CARD_H, CARD_W, dtype=torch.uint8, device=self.device),
                torch.full((1,), 5.0, device=self.device))

    @torch.inference_mode()
    def _capture(self) -> None:
        torch.backends.cudnn.benchmark = True
        self.static_in = self._inputs()
        side = torch.cuda.Stream(self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side):                            # warm-up: cuDNN picks kernels before capture
            for _ in range(3):
                self.model(*self.static_in)
        torch.cuda.current_stream(self.device).wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.static_out = self.model(*self.static_in)

    @torch.inference_mode()
    def __call__(self, arena: np.ndarray, cards: np.ndarray, elixir: float):
        """One observation (no batch dim) -> (card_logits (1,5), place_logits (1,4,32,18), value (1,))."""
        a = torch.as_tensor(np.ascontiguousarray(arena))[None]
        c = torch.as_tensor(np.ascontiguousarray(cards))[None]
        if self.graph is None:
            return self.model(a.to(self.device), c.to(self.device),
                              torch.tensor([float(elixir)], device=self.device))
        sa, sc, se = self.static_in
        sa.copy_(a, non_blocking=True)
        sc.copy_(c, non_blocking=True)
        se.fill_(float(elixir))
        self.graph.replay()
        return tuple(o.clone() for o in self.static_out)
