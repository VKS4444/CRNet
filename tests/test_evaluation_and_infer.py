"""Offline held-out evaluation (split, scoring maths, baselines), soft placement targets, and the
CUDA-Graph inference path (same outputs as eager)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from crbot.config import GRID_H, GRID_W, N_CARDS, WAIT
from crbot.evaluation import N_TILES, heldout_split, model_predictor, random_predictor, score
from crbot.infer import FastPolicy
from crbot.model import CRNet
from crbot.storage import DATA_DIR, save_match
from train_bc import tile_targets


def batch(cards, tiles):
    n = len(cards)
    return (torch.zeros(n, 9, 128, 72, dtype=torch.uint8), torch.zeros(n, N_CARDS, 3, 40, 32, dtype=torch.uint8),
            torch.full((n,), 5.0), torch.tensor(cards), torch.tensor(tiles))


def fixed(card_pred, tile_pred):
    """A predictor that always answers card_pred and ranks tile_pred first for every card."""
    def predict(arena, cards, elixir):
        b = arena.shape[0]
        cl = torch.zeros(b, N_CARDS + 1)
        cl[:, card_pred] = 1
        pl = torch.zeros(b, N_CARDS, N_TILES)
        pl[:, :, tile_pred] = 1
        return cl, pl
    return predict


def test_score_hand_computed():
    approx = lambda v: pytest.approx(v, abs=1e-4)              # scores are rounded to 4 places
    t0 = 10 * GRID_W + 5
    loader = [batch([0, 0, WAIT, 1], [t0, t0 + 3, -1, t0])]
    s = score(fixed(0, t0), loader)
    assert s["ticks"] == 4 and s["plays"] == 3
    assert s["card_acc"] == approx(2 / 4)            # right on the two slot-0 plays only
    assert s["play_acc"] == approx(2 / 3)
    assert s["tile_top1"] == approx(2 / 3)           # exact tile on plays 1 and 4
    assert s["tile_err"] == approx(1.0)              # 0 + 3 + 0 tiles, over 3 plays
    assert s["near2"] == approx(2 / 3)


def test_random_baseline_is_near_chance():
    rng = np.random.default_rng(0)
    cards = rng.integers(0, N_CARDS, 2000).tolist()
    tiles = rng.integers(0, N_TILES, 2000).tolist()
    s = score(random_predictor(0), [batch(cards, tiles)])
    assert s["play_acc"] == pytest.approx(1 / 4, abs=0.04)
    assert s["tile_top5"] == pytest.approx(5 / N_TILES, abs=0.01)


def test_heldout_split_is_deterministic_and_disjoint():
    for i in range(10):
        save_match(DATA_DIR / f"split_{i:02d}.npz", np.zeros((2, 3, 128, 72), np.uint8),
                   np.zeros((2, 4, 3, 40, 32), np.uint8), np.full(2, 5.0), np.full(2, WAIT), np.full(2, -1), 1)
    tr1, va1 = heldout_split("split_*.npz", 0.2, seed=0)
    tr2, va2 = heldout_split("split_*.npz", 0.2, seed=0)
    assert va1 == va2 and len(va1) == 2 and not set(tr1) & set(va1) and len(tr1) + len(va1) == 10
    assert heldout_split("split_*.npz", 0.2, seed=1)[1] != va1


def test_model_predictor_shapes():
    torch.manual_seed(0)
    cl, pl = model_predictor(CRNet().eval(), "cpu")(*batch([0, WAIT], [5, -1])[:3])
    assert cl.shape == (2, N_CARDS + 1) and pl.shape == (2, N_CARDS, N_TILES)


@pytest.mark.parametrize("sigma", [0.0, 1.0, 2.0])
def test_tile_targets(sigma):
    tile = torch.tensor([0, 15 * GRID_W + 9])
    t = tile_targets(tile, sigma)
    assert t.shape == (2, GRID_H * GRID_W)
    assert torch.allclose(t.sum(1), torch.ones(2))
    assert (t.argmax(1) == tile).all()                       # peak sits on the demonstrated tile
    if sigma == 0:
        assert t.max() == 1.0
    else:                                                    # neighbours share credit, far tiles almost none
        assert t[1, tile[1] + 1] > t[1, tile[1] + 5] > 0


def test_fast_policy_eager_matches_model():
    torch.manual_seed(0)
    m = CRNet().eval()
    arena = np.random.default_rng(0).integers(0, 255, (9, 128, 72), dtype=np.uint8)
    cards = np.random.default_rng(1).integers(0, 255, (N_CARDS, 3, 40, 32), dtype=np.uint8)
    out = FastPolicy(m, "cpu")(arena, cards, 6.5)
    with torch.inference_mode():
        ref = m(torch.from_numpy(arena)[None], torch.from_numpy(cards)[None], torch.tensor([6.5]))
    assert all(torch.allclose(a, b) for a, b in zip(out, ref))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_cuda_graph_matches_eager_for_new_inputs():
    torch.manual_seed(0)
    m = CRNet().cuda().eval()
    graph, eager = FastPolicy(m, "cuda", use_graph=True), FastPolicy(m, "cuda", use_graph=False)
    rng = np.random.default_rng(0)
    for elixir in (2.0, 9.5):                                  # replay must pick up fresh inputs each call
        arena = rng.integers(0, 255, (9, 128, 72), dtype=np.uint8)
        cards = rng.integers(0, 255, (N_CARDS, 3, 40, 32), dtype=np.uint8)
        for a, b in zip(graph(arena, cards, elixir), eager(arena, cards, elixir)):
            assert torch.allclose(a, b, atol=1e-4)
