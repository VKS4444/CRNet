"""End to end, offline: synthetic matches -> imitation training from blank weights -> held-out
evaluation against the random / naive baselines. Same CLIs a judge would run, on a tiny budget."""
from __future__ import annotations

import json
import sys

import numpy as np
import pytest

import evaluate_offline
import train_bc
from crbot.config import GRID_W, WAIT
from crbot.model import read_ckpt
from crbot.runlog import CKPT_DIR, METRICS, RUNS, read
from crbot.storage import DATA_DIR, save_match


def synthetic_match(path, seed, n=24):
    """A learnable toy rule: when the arena's top-left pixel is bright, play slot 1 on a fixed tile."""
    rng = np.random.default_rng(seed)
    frames = rng.integers(0, 60, (n, 3, 128, 72), dtype=np.uint8)
    trigger = rng.random(n) < 0.5
    frames[trigger, :, :8, :8] = 250
    card = np.where(trigger, 1, WAIT)
    tile = np.where(trigger, 20 * GRID_W + 6, -1)
    save_match(path, frames, np.zeros((n, 4, 3, 40, 32), np.uint8), np.full(n, 6.0), card, tile, 1)


@pytest.fixture
def toy_data():
    for i in range(8):
        synthetic_match(DATA_DIR / f"pipe_{i}.npz", i)
    for f in list(CKPT_DIR.glob("bc_*.pt")) + [METRICS]:
        f.unlink(missing_ok=True)


def run_cli(monkeypatch, module, *argv):
    monkeypatch.setattr(sys, "argv", [module.__name__, *argv])
    module.main()


def test_train_then_evaluate_offline(monkeypatch, toy_data):
    run_cli(monkeypatch, train_bc, "--epochs", "3", "--bs", "16", "--pattern", "pipe_*.npz", "--extra-train", "",
            "--val-frac", "0.25")
    rows = [r for r in read(METRICS) if r["stage"] == "bc"]
    assert [r["epoch"] for r in rows] == [1, 2, 3]
    assert rows[-1]["train_loss"] < rows[0]["train_loss"]                 # it learns
    assert len(rows[0]["heatmap"]) == 32                                  # per-epoch heatmap for the dashboard
    assert read_ckpt(CKPT_DIR / "bc_best.pt")["epoch"] in (1, 2, 3)

    run_cli(monkeypatch, evaluate_offline, "--pattern", "pipe_*.npz", "--val-frac", "0.25")
    ev = json.loads((RUNS / "offline_eval.json").read_text())
    names = [r["name"] for r in ev["rows"]]
    assert names[:3] == ["random", "naive prior", "untrained"] and "bc_best" in names
    assert len(ev["heldout_matches"]) == 2 and ev["train_matches"] == 6   # 25% held out, never trained on
    best = next(r for r in ev["rows"] if r["name"] == "bc_best")
    assert 0.0 <= best["play_acc"] <= 1.0 and best["tile_err"] >= 0.0
