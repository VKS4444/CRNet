"""Score every checkpoint against baselines on held-out matches -> runs/offline_eval.json

  python evaluate_offline.py                  # random policy, naive prior, untrained net, every BC epoch, bc_best

No emulator needed and fully reproducible: the held-out matches are the ones train_bc.py never
trained on (same seed and split), and all ticks are scored, not a sample.

Baselines
  random      uniform-random card and tile
  naive prior always the most common action of the training set, at its most common tile
  untrained   CRNet with blank seed-0 weights (epoch 0)
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from crbot.config import GRID_H, GRID_W, N_CARDS, WAIT
from crbot.dataset import MatchDataset
from crbot.evaluation import N_TILES, heldout_split, model_predictor, random_predictor, score
from crbot.model import CRNet, load_ckpt, read_ckpt
from crbot.runlog import CKPT_DIR, RUNS

OUT = RUNS / "offline_eval.json"


def prior_predictor(train_files):
    """Naive bot: the training set's most frequent action, placed on its most frequent tile."""
    card_counts = np.zeros(N_CARDS + 1)
    tile_counts = np.zeros(N_TILES)
    for f in train_files:
        d = np.load(f)
        card_counts += np.bincount(d["card"], minlength=N_CARDS + 1)
        played = d["tile"][d["card"] != WAIT]
        tile_counts += np.bincount(played, minlength=N_TILES)
    cl = torch.tensor(card_counts, dtype=torch.float32)
    pl = torch.tensor(tile_counts, dtype=torch.float32).expand(N_CARDS, N_TILES)

    def predict(arena, cards, elixir):
        b = arena.shape[0]
        return cl.expand(b, -1), pl.expand(b, -1, -1)
    return predict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="teacher2_*.npz,video_*.npz", help="same as train_bc.py")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    train_files, held = heldout_split(args.pattern, args.val_frac, args.seed)
    if not held:
        raise SystemExit("no match shards in data/matches")
    ds = MatchDataset(held, wait_keep=1.0, augment=False)         # every held-out tick, no augmentation
    loader = DataLoader(ds, 128, shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = [{"name": "random", "epoch": None, **score(random_predictor(args.seed), loader)},
            {"name": "naive prior", "epoch": None, **score(prior_predictor(train_files), loader)}]
    torch.manual_seed(0)
    rows.append({"name": "untrained", "epoch": 0, **score(model_predictor(CRNet().to(device).eval(), device), loader)})
    for p in sorted(CKPT_DIR.glob("bc_epoch_*.pt")) + [CKPT_DIR / "bc_best.pt"]:
        if p.exists():
            rows.append({"name": p.stem, "epoch": read_ckpt(p).get("epoch", 0),
                         **score(model_predictor(load_ckpt(p, device), device), loader)})
        print(rows[-1], flush=True)

    out = {"heldout_matches": [f.name for f in held], "train_matches": len(train_files),
           "grid": [GRID_H, GRID_W], "rows": rows}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    best = next(r for r in rows if r["name"] == "bc_best")
    for r in rows[:3] + [best]:
        print(f"{r['name']:>12}: card {r['card_acc']:.1%} | slot {r['play_acc']:.1%} | tile top-1 {r['tile_top1']:.1%} "
              f"top-5 {r['tile_top5']:.1%} | within 2 tiles {r['near2']:.1%} | error {r['tile_err']:.2f} tiles")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
