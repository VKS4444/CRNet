"""Every test runs against a throwaway CRBOT_ROOT (its own config.json, data/, runs/), with a copy of
the repo's templates, so the suite never touches real recordings or checkpoints and needs no emulator."""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="crnet_tests_"))
shutil.copytree(REPO / "templates", TMP / "templates")
os.environ["CRBOT_ROOT"] = str(TMP)            # must be set before any crbot import
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(2)


@pytest.fixture(scope="session")
def root() -> Path:
    return TMP


@pytest.fixture(scope="session")
def cfg():
    from crbot.config import load_config
    return load_config()


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def paint(img: np.ndarray, box, rgb) -> None:
    """Fill a normalised [x0, y0, x1, y1] box of an HxWx3 image."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    img[int(y0 * h):max(int(y1 * h), int(y0 * h) + 1), int(x0 * w):int(x1 * w)] = rgb


@pytest.fixture
def battle_screen(cfg):
    """A synthetic 450x800 in-battle screen: green grass, blue hand strip, elixir bar 7/10."""
    img = np.zeros((800, 450, 3), np.uint8)
    img[:] = (90, 160, 60)                                   # grass (g > r)
    paint(img, cfg.hand_panel, (9, 89, 153))
    x0, y0, x1, y1 = cfg.elixir_bar
    paint(img, cfg.elixir_bar, (4, 54, 123))                 # empty elixir
    paint(img, (x0, y0, x0 + 0.7 * (x1 - x0), y1), (220, 40, 230))
    return img
