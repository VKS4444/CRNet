"""Match shards + dataset sampling/augmentation, and the scripted teacher's decisions on synthetic boards."""
from __future__ import annotations

import numpy as np
import pytest
from conftest import paint

from crbot.cards import DECK, REF_DIR
from crbot.config import GRID_W, WAIT
from crbot.dataset import MatchDataset, match_files
from crbot.storage import DATA_DIR, save_match
from crbot.teacher import Teacher


def shard(name, result, n=20, plays=((3, 0, 22 * GRID_W + 4),)):
    card = np.full(n, WAIT); tile = np.full(n, -1)
    for i, c, t in plays:
        card[i], tile[i] = c, t
    path = DATA_DIR / name
    save_match(path, np.zeros((n, 3, 128, 72), np.uint8), np.zeros((n, 4, 3, 40, 32), np.uint8),
               np.full(n, 5.0), card, tile, result)
    return path


def test_match_files_accepts_several_globs():
    a, b = shard("teacher2_a.npz", 1), shard("video_b.npz", -1)
    shard("teacher_old.npz", 0)
    assert set(match_files("teacher2_*.npz, video_*.npz")) == {a, b}


def test_result_weighting_and_wait_subsampling():
    win = MatchDataset([shard("w.npz", 1)], wait_keep=0.0, augment=False, result_weight={1: 3, -1: 0.5})
    assert len(win) == 3 and win.n_actions() == 3          # the one play, repeated 3x; WAITs dropped
    losses = [MatchDataset([shard(f"l{i}.npz", -1)], wait_keep=0.0, augment=False, seed=i,
                           result_weight={-1: 0.5}) for i in range(40)]
    share = np.mean([len(d) for d in losses])
    assert 0.3 < share < 0.7                                # a loss is kept about half the time


def test_mirror_augmentation_flips_tile():
    ds = MatchDataset([shard("m.npz", 1)], wait_keep=0.0, augment=True, result_weight={1: 1})
    seen = set()
    for _ in range(60):
        *_, tile = ds[0]
        seen.add(int(tile))
    assert seen == {22 * GRID_W + 4, 22 * GRID_W + (GRID_W - 1 - 4)}


# ------------------------------------------------------------------ teacher
@pytest.fixture
def hand():
    """The 4 hand crops (CHW) of real reference cards: knight, archers, giant, arrows."""
    if not REF_DIR.exists():
        pytest.skip("no card references")
    return np.stack([np.load(REF_DIR / f"{n}.npy") for n in ("knight", "archers", "giant", "arrows")])


def board(cfg, enemies=()):
    img = np.zeros((800, 450, 3), np.uint8)
    img[:] = (90, 160, 60)
    x0, y0, x1, y1 = cfg.arena
    for col, row in enemies:                                # bright red badge + HP bar
        cx = x0 + (col + 0.5) / 18 * (x1 - x0)
        cy = y0 + (row - 0.5) / 32 * (y1 - y0)
        paint(img, (cx - 0.012, cy - 0.004, cx + 0.012, cy + 0.004), (235, 30, 40))
    return img


def test_teacher_waits_with_nothing_to_do(cfg, hand):
    t = Teacher(cfg, seed=0)
    assert t.act(board(cfg), hand, 5.0) == (WAIT, -1)


def test_teacher_defends_a_crossed_push_on_its_side(cfg, hand):
    t = Teacher(cfg, seed=0)
    slot, tile = t.act(board(cfg, [(4, 20)]), hand, 6.0)    # one enemy across the river, left lane
    assert slot != WAIT
    row, col = divmod(tile, GRID_W)
    assert row >= 17 and col < GRID_W // 2 + 1                # placed on our half, on the threatened side


def test_teacher_starts_a_giant_push_when_flush(cfg, hand):
    t = Teacher(cfg, seed=0)
    slot, tile = t.act(board(cfg), hand, 9.0)
    assert slot == 2 and DECK["giant"].cost == 5             # Giant from slot 2
    assert divmod(tile, GRID_W)[0] == 30                      # behind the king tower


def test_teacher_never_plays_unaffordable(cfg, hand):
    t = Teacher(cfg, seed=0)
    assert t.act(board(cfg, [(4, 20)]), hand, 1.0) == (WAIT, -1)
