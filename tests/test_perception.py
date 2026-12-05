"""Screen reading on synthetic screens: elixir, battle detection, tile mapping, tower HP, deploy tint,
enemy detection, card recognition and the video play extractor's signals."""
from __future__ import annotations

import numpy as np
import pytest
from conftest import paint

from crbot.config import GRID_H, GRID_W
from crbot.towers import BARS, TowerTracker, deploy_overlay, tower_hp
from crbot.video import grass_share, label_grid, slot_states
from crbot.vision import Vision, screen_to_slot, screen_to_tile, tile_to_screen


# ------------------------------------------------------------------ vision
def test_elixir_and_battle(cfg, battle_screen):
    v = Vision(cfg)
    assert v.elixir(battle_screen) == pytest.approx(7.0, abs=0.2)
    assert v.in_battle(battle_screen)
    menu = battle_screen.copy()
    paint(menu, cfg.hand_panel, (200, 200, 200))           # no blue hand strip -> not a match
    assert not v.in_battle(menu)


def test_observation_shapes(cfg, battle_screen):
    obs = Vision(cfg).observe(battle_screen)
    assert obs.arena.shape == (9, 128, 72) and obs.cards.shape == (4, 3, 40, 32)


@pytest.mark.parametrize("col,row", [(0, 0), (9, 16), (17, 31), (3, 27)])
def test_tile_mapping_round_trips(cfg, col, row):
    assert screen_to_tile(cfg, *tile_to_screen(cfg, col, row)) == (col, row)


def test_off_arena_and_slots(cfg):
    assert screen_to_tile(cfg, 0.01, 0.99) is None
    for i, (x, y) in enumerate(cfg.card_slots):
        assert screen_to_slot(cfg, x, y) == i
    assert screen_to_slot(cfg, 0.5, 0.3) is None


# ------------------------------------------------------------------ towers
def bars_screen(hp: dict):
    img = np.zeros((800, 450, 3), np.uint8)
    img[:] = (90, 160, 60)
    for name, (x0, y0, x1, y1, col) in BARS.items():
        frac = hp.get(name, 1.0)
        rgb = (230, 40, 60) if col == "red" else (40, 110, 230)
        paint(img, (x0, y0, x0 + frac * (x1 - x0), y1), rgb)
    return img


def test_tower_hp_reads_bar_fraction():
    hp = tower_hp(bars_screen({"enemy_left": 0.5, "our_right": 0.25}))
    assert hp["enemy_left"] == pytest.approx(0.5, abs=0.05)
    assert hp["our_right"] == pytest.approx(0.25, abs=0.05)
    assert hp["enemy_right"] == pytest.approx(1.0, abs=0.05)


def test_tracker_destroyed_is_sticky_and_needs_persistence():
    t = TowerTracker()
    gone = bars_screen({"enemy_left": 0.0})
    for _ in range(t.GONE_TICKS + 2):                       # median filter + persistence before it counts
        t.update(gone)
    assert t.hp["enemy_left"] == 0.0
    t.update(bars_screen({}))                               # a full bar later can't resurrect it
    assert t.hp["enemy_left"] == 0.0
    assert t.crowns() == (1, 0) and t.result() == "win"


def test_tracker_ignores_one_frame_glitch():
    t = TowerTracker()
    for _ in range(4):
        t.update(bars_screen({}))
    t.update(bars_screen({"our_left": 0.0}))                # a troop covers the bar for one frame
    assert t.hp["our_left"] == pytest.approx(1.0, abs=0.05)


def test_reward_delta_sign():
    t = TowerTracker()
    prev = dict(t.hp)
    cur = dict(prev, enemy_left=0.6, our_right=0.9)
    assert t.reward_delta(prev, cur) == pytest.approx(0.4 - 0.1)


def test_deploy_overlay_detects_red_tint():
    img = bars_screen({})
    assert not deploy_overlay(img)
    img[int(0.30 * 800):int(0.38 * 800)] = (200, 90, 60)   # "can't deploy here" tint
    assert deploy_overlay(img)


# ------------------------------------------------------------------ video extractor signals
def test_slot_states():
    rng = np.random.default_rng(0)
    card = rng.integers(0, 255, (3, 40, 32), dtype=np.uint8)            # busy picture
    empty = np.zeros((3, 40, 32), np.uint8); empty[0], empty[1], empty[2] = 90, 50, 40   # flat brown
    other = np.full((3, 40, 32), 120, np.uint8)                          # flat grey: menu, not a slot
    assert slot_states(np.stack([card, empty, other, card])) == ["card", "empty", "other", "card"]


def test_label_grid_finds_new_white_text(cfg):
    img = np.zeros((800, 450, 3), np.uint8)
    img[:] = (90, 160, 60)
    assert label_grid(img, cfg).sum() == 0
    x0, y0, x1, y1 = cfg.arena
    cx, cy = int((x0 + 0.5 * (x1 - x0)) * 450), int((y0 + 0.6 * (y1 - y0)) * 800)
    img[cy:cy + 6, cx - 20:cx + 20] = 255                                # a white label
    g = label_grid(img, cfg)
    r, c = np.unravel_index(int(g.argmax()), g.shape)
    assert g.shape == (GRID_H, GRID_W)
    assert abs(c - GRID_W // 2) <= 2 and abs(r - int(0.6 * GRID_H)) <= 1


def test_grass_share():
    img = np.zeros((800, 450, 3), np.uint8)
    assert grass_share(img) == 0.0
    img[:] = (120, 170, 60)                                              # yellow-green arena grass
    assert grass_share(img) == 1.0
