"""Tiny JSON logging shared by trainers, the live agent and the dashboard."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .config import ROOT

RUNS = ROOT / "runs"
CKPT_DIR = RUNS / "ckpt"
METRICS = RUNS / "metrics.jsonl"      # one line per training epoch (BC or RL)
WINRATE = RUNS / "winrate.jsonl"      # one line per evaluated checkpoint
LIVE = RUNS / "live.json"             # latest live-agent state (heatmap etc.)


def append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"time": time.time(), **row}
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    for _ in range(5):                       # Windows: fails while a reader has the file open
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.01)
