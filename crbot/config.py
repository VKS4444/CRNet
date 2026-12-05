"""Screen layout + runtime config.

All screen regions are NORMALISED (0..1) against the emulator's portrait
resolution, so the same config works at 720x1280, 900x1600, 1080x1920 ...
Defaults are approximate for Clash Royale in a 9:16 BlueStacks instance:
run `python tools/calibrate.py` and tweak config.json until the overlay lines up.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

# data/, runs/, templates/ and config.json live here (override for tests)
ROOT = Path(os.environ.get("CRBOT_ROOT", Path(__file__).resolve().parent.parent))
CONFIG_PATH = ROOT / "config.json"

GRID_W, GRID_H = 18, 32          # Clash Royale arena tile grid (cols x rows)
OBS_W, OBS_H = 72, 128           # arena observation size fed to the network (4 px per tile)
CARD_W, CARD_H = 32, 40          # per-card crop size
N_CARDS = 4
WAIT = N_CARDS                   # action index for "do nothing"
FRAME_STACK = 3                  # current frame + 2 previous ones (motion)


@dataclass
class Config:
    # --- ADB / BlueStacks -------------------------------------------------
    adb_path: str = r"C:\Program Files\BlueStacks_nxt\HD-Adb.exe"
    device: str = "127.0.0.1:5555"          # BlueStacks Settings > Advanced > Android Debug Bridge
    use_stream: bool = True                 # H.264 screen stream (fast) instead of screencap (~700 ms)

    # --- regions, normalised [x0, y0, x1, y1] ------------------------------
    # calibrated on BlueStacks 900x1600 in battle: princess towers x=213/686 -> 43 px/tile, river centre y=685
    arena: list = field(default_factory=lambda: [0.0694, 0.0641, 0.9294, 0.7919])
    # centre of each of the 4 hand slots, normalised [x, y]
    card_slots: list = field(default_factory=lambda: [[0.313, 0.891], [0.500, 0.891], [0.689, 0.891], [0.874, 0.891]])
    card_size: list = field(default_factory=lambda: [0.160, 0.115])   # w, h of one card crop
    elixir_bar: list = field(default_factory=lambda: [0.2678, 0.9675, 0.9678, 0.986])

    hand_panel: list = field(default_factory=lambda: [0.20, 0.815, 0.96, 0.826])  # blue strip above the cards, only in battle

    winner_split_y: float = 0.33            # "Winner!" below this (normalised y) = our win

    # --- touch recording (record.py) -------------------------------------
    touch_swap_xy: bool = False
    touch_flip_x: bool = False
    touch_flip_y: bool = False

    # --- live play -------------------------------------------------------
    decision_hz: float = 2.0                # decisions per second
    min_play_prob: float = 0.35             # play only if P(card) beats this
    card_costs: list = field(default_factory=lambda: [0, 0, 0, 0])  # optional: known deck costs by slot (0 = unknown)

    # Taps (normalised x, y, delay_s) that start a new Training Camp match from the
    # result screen. Calibrate for your client language/layout.
    restart_sequence: list = field(default_factory=lambda: [
        # measured on BlueStacks 900x1600; none of these lie near the ladder "Battle" button (y~0.78)
        [0.50, 0.900, 5.0],   # "OK" on the results screen
        [0.911, 0.106, 2.0],  # top-right menu (hamburger)
        [0.598, 0.325, 2.5],  # "Training Camp"
        [0.680, 0.578, 6.0],  # "OK" on "Do you want to start a training match?" -> loading
    ])

    def save(self, path: Path = CONFIG_PATH) -> None:
        path.write_text(json.dumps(asdict(self), indent=2))

    def validate(self) -> None:
        """Reject a malformed config.json early with a clear message (instead of odd taps later)."""
        def box(name, v, n=4):
            if not (isinstance(v, list) and len(v) == n and all(isinstance(x, (int, float)) and 0 <= x <= 1 for x in v)):
                raise ValueError(f"config.{name} must be {n} numbers in 0..1, got {v!r}")
        for name in ("arena", "elixir_bar", "hand_panel"):
            box(name, getattr(self, name))
        box("card_size", self.card_size, 2)
        if not (isinstance(self.card_slots, list) and len(self.card_slots) == N_CARDS):
            raise ValueError("config.card_slots must list 4 [x, y] pairs")
        for i, s in enumerate(self.card_slots):
            box(f"card_slots[{i}]", s, 2)
        if not 0 < float(self.decision_hz) <= 10:
            raise ValueError("config.decision_hz must be in (0, 10]")
        if not 0 <= float(self.min_play_prob) <= 1:
            raise ValueError("config.min_play_prob must be in 0..1")
        if not isinstance(self.device, str) or not self.device or any(c in self.device for c in " ;&|\"'"):
            raise ValueError("config.device must be a host:port or serial, e.g. 127.0.0.1:5555")


def load_config(path: Path = CONFIG_PATH) -> Config:
    cfg = Config()
    if path.exists():
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            raise ValueError(f"{path} must hold a JSON object")
        for k, v in data.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    else:
        cfg.save(path)
    cfg.validate()
    return cfg


def ffmpeg_path(cfg: Config | None = None) -> str:
    """ffmpeg for decoding the screen stream / videos: $CRBOT_FFMPEG, else the copy that ships
    next to BlueStacks' adb, else ffmpeg on PATH."""
    import shutil
    env = os.environ.get("CRBOT_FFMPEG")
    if env:
        return env
    adb = Path((cfg or Config()).adb_path)
    bundled = adb.with_name("ffmpeg.exe")
    if bundled.exists():
        return str(bundled)
    return shutil.which("ffmpeg") or str(bundled)
