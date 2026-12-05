"""Rebuild training_evidence/ (charts + JSON) from the run logs and match shards.

  python tools/build_evidence.py

Reads runs/metrics.jsonl (BC epochs), runs/offline_eval.json (evaluate_offline.py), runs/winrate.jsonl
(live evaluate.py, if any) and the result stored in every data/matches/*.npz shard. Needs matplotlib.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))   # run from tools/: make crbot importable

import hashlib
import json
from collections import Counter

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from crbot.config import ROOT  # noqa: E402
from crbot.dataset import match_files  # noqa: E402
from crbot.runlog import CKPT_DIR, METRICS, RUNS, WINRATE, read  # noqa: E402
from evaluate import wilson  # noqa: E402

OUT = ROOT / "training_evidence"
CHARTS = OUT / "charts"
RESULT = {1: "win", 0: "draw", -1: "loss", 2: "unknown"}
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})


def live_results(pattern: str) -> dict:
    files = match_files(pattern)
    res = [RESULT[int(np.load(f)["result"])] for f in files]
    c = Counter(res)
    decided = c["win"] + c["loss"] + c["draw"]
    lo, hi = wilson(c["win"], decided)
    return {"matches": len(res), "win": c["win"], "loss": c["loss"], "draw": c["draw"],
            "win_rate": round(c["win"] / max(decided, 1), 3), "ci95": [round(lo, 3), round(hi, 3)],
            "sequence": res}


def chart_bc(rows):
    ep = [r["epoch"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(ep, [r["train_loss"] for r in rows], label="train loss")
    ax[0].plot(ep, [r["val_loss"] for r in rows], label="held-out loss")
    ax[0].set(xlabel="epoch", ylabel="loss", title="Imitation loss")
    ax[0].legend()
    ax[1].plot(ep, [r["val_play_acc"] for r in rows], label="card slot (plays)")
    ax[1].plot(ep, [r["val_place_top5"] for r in rows], label="tile top-5")
    ax[1].plot(ep, [r["val_place_top1"] for r in rows], label="tile top-1")
    ax[1].set(xlabel="epoch", ylabel="held-out accuracy", title="Held-out accuracy by epoch", ylim=(0, 1))
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(CHARTS / "01_imitation_training.png")
    plt.close(fig)


def chart_offline(ev):
    rows = ev["rows"]
    named = {r["name"]: r for r in rows}
    epochs = [r for r in rows if r["name"].startswith("bc_epoch") or r["name"] == "untrained"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ep = [r["epoch"] for r in epochs]
    ax[0].plot(ep, [r["tile_err"] for r in epochs], "o-", ms=3, label="CRNet (epoch 0 = blank weights)")
    for name, style in (("random", ":"), ("naive prior", "--")):
        ax[0].axhline(named[name]["tile_err"], ls=style, color="grey", label=name)
    ax[0].set(xlabel="epoch", ylabel="tiles (lower is better)", title="Placement error on held-out matches")
    ax[0].legend()
    ax[1].plot(ep, [r["play_acc"] for r in epochs], "o-", ms=3, label="CRNet")
    for name, style in (("random", ":"), ("naive prior", "--")):
        ax[1].axhline(named[name]["play_acc"], ls=style, color="grey", label=name)
    ax[1].set(xlabel="epoch", ylabel="accuracy", title="Right card slot on held-out plays", ylim=(0, 1))
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(CHARTS / "02_heldout_by_epoch.png")
    plt.close(fig)

    show = ["random", "naive prior", "untrained", "bc_best"]
    keys = [("play_acc", "card slot"), ("tile_top5", "tile top-5"), ("near2", "within 2 tiles")]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    w = 0.2
    for i, name in enumerate(show):
        ax.bar(np.arange(len(keys)) + (i - 1.5) * w, [named[name][k] for k, _ in keys], w, label=name)
    ax.set_xticks(range(len(keys)), [label for _, label in keys])
    ax.set(ylabel="share of held-out plays", title="Final checkpoint vs baselines (held-out matches)", ylim=(0, 1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS / "03_final_vs_baselines.png")
    plt.close(fig)


def chart_live(teacher):
    seq = teacher["sequence"]
    wins = np.cumsum([r == "win" for r in seq])
    rate = wins / np.arange(1, len(seq) + 1)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(range(1, len(seq) + 1), rate, "o-", ms=3)
    ax.set(xlabel="match", ylabel="running win rate", ylim=(0, 1),
           title=f"Teacher in live Training Camp: {teacher['win']}W-{teacher['loss']}L-{teacher['draw']}D")
    fig.tight_layout()
    fig.savefig(CHARTS / "04_live_teacher_training_camp.png")
    plt.close(fig)


def main() -> None:
    CHARTS.mkdir(parents=True, exist_ok=True)
    bc = [r for r in read(METRICS) if r.get("stage") == "bc"]
    ev = json.loads((RUNS / "offline_eval.json").read_text())
    teacher = live_results("teacher2_*.npz")
    chart_bc(bc)
    chart_offline(ev)
    chart_live(teacher)
    ckpt = CKPT_DIR / "bc_best.pt"
    summary = {
        "bc_epochs": len(bc),
        "bc_curve": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ("heatmap", "time")}
                     for r in bc],
        "offline_eval": ev,
        "live_training_camp": {"teacher_v2": teacher, "crnet": read(WINRATE)},
        "data": {p: len(match_files(p)) for p in ("teacher2_*.npz", "teacher_*.npz", "video_*.npz")},
        "submission_checkpoint": {"path": "runs/ckpt/bc_best.pt",
                                  "sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest() if ckpt.exists() else None},
    }
    (OUT / "evidence.json").write_text(json.dumps(summary, indent=1))
    print(f"wrote {OUT / 'evidence.json'} and {len(list(CHARTS.glob('*.png')))} charts")


if __name__ == "__main__":
    main()
