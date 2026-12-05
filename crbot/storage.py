"""Torch-free helpers: match shard writing, safe Training Camp restart, the training-match gate."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .config import ROOT, Config

DATA_DIR = ROOT / "data" / "matches"


def save_match(path: Path, frames, cards, elixir, card, tile, result: int, **extra) -> None:
    """extra arrays (e.g. hp=(N,6) tower HP per tick) are stored alongside."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, frames=np.asarray(frames, np.uint8), cards=np.asarray(cards, np.uint8),
                        elixir=np.asarray(elixir, np.float32), card=np.asarray(card, np.int64),
                        tile=np.asarray(tile, np.int64), result=np.int64(result), **extra)


def restart_match(adb, cfg: Config, vision=None) -> bool:
    """Start a new Training Camp match. Never taps blind: the final OK is only pressed while the
    'Do you want to start a training match?' dialog is verified on screen. Returns success."""
    if vision is None:
        from .vision import Vision
        vision = Vision(cfg)
    (okx, oky, _), (hx, hy, _), (tx, ty, _), (dx, dy, _) = cfg.restart_sequence

    def wait_for(name, timeout):
        t_end = time.time() + timeout
        while time.time() < t_end:
            if vision.has(adb.screenshot(), name):
                return True
            time.sleep(0.3)
        return False

    t_end = time.time() + 90
    while time.time() < t_end:                      # a small state machine: act only on what is seen
        img = adb.screenshot()
        if vision.has(img, "tc_dialog"):            # "Do you want to start a training match?"
            adb.tap(dx, dy)
            t_battle = time.time() + 20
            while time.time() < t_battle:
                if vision.in_battle(adb.screenshot()):
                    return True
                time.sleep(0.5)
            return False
        if vision.templates.get("conn_lost") is not None and vision.has(img, "conn_lost"):
            adb.tap(0.244, 0.548)                   # "Connection lost" -> RETRY LOGIN (same account, no credentials)
            time.sleep(8.0)                         # the game reloads to the main screen
            t_end = max(t_end, time.time() + 180)   # reconnecting to Supercell can take minutes
            continue
        if vision.has(img, "exit_dialog"):          # "Exit Clash Royale?" -> Cancel
            adb.tap(0.311, 0.617)
        elif vision.has(img, "ok_button"):          # results screen
            adb.tap(okx, oky)
        elif vision.has(img, "tc_menu_button"):     # menu open -> Training Camp
            adb.tap(tx, ty)
            wait_for("tc_dialog", 5)
            continue
        elif vision.has(img, "hamburger"):          # main screen -> open the menu
            adb.tap(hx, hy)
            wait_for("tc_menu_button", 4)
            continue
        elif vision.in_battle(img):
            return False                            # a match is already running: don't touch it
        time.sleep(1.0)                             # transition / unknown screen: just wait
    return False


def confirm_training(adb, vision, seconds: float = 6.0) -> bool:
    """Watch the first seconds of a match: True only if the opponent is a 'Trainer' bot."""
    t_end = time.time() + seconds
    while time.time() < t_end:
        if vision.is_training_opponent(adb.screenshot()):
            return True
        time.sleep(0.25)
    return False


def sit_out(adb, vision, max_s: float = 300) -> None:
    """Do nothing until the current (non-training) match is over."""
    t_end = time.time() + max_s
    while time.time() < t_end and vision.match_result(adb.screenshot()) is None:
        time.sleep(1)
