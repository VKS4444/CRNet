"""Stage 1 - imitation learning (behaviour cloning) from blank weights.

  python train_bc.py --epochs 30

Every epoch: a checkpoint runs/ckpt/bc_epoch_XXX.pt, a metrics row and the
average validation placement heatmap (for the dashboard's Epoch-1 -> final view).
"""
from __future__ import annotations

import argparse
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from crbot.config import GRID_H, GRID_W
from crbot.dataset import MatchDataset, match_files
from crbot.evaluation import heldout_split
from crbot.model import WAIT, CRNet, count_params, save_ckpt
from crbot.runlog import CKPT_DIR, METRICS, append


def tile_targets(tile: torch.Tensor, sigma: float) -> torch.Tensor:
    """Soft placement targets: a Gaussian around the demonstrated tile (sigma in tiles).

    A drop one tile off is almost as good as the exact tile, so neighbours share the credit;
    sigma=0 gives the one-hot target."""
    if sigma <= 0:
        return F.one_hot(tile, GRID_H * GRID_W).float()
    rows = torch.arange(GRID_H, device=tile.device).repeat_interleave(GRID_W)
    cols = torch.arange(GRID_W, device=tile.device).repeat(GRID_H)
    d2 = (rows[None] - (tile // GRID_W)[:, None]) ** 2 + (cols[None] - (tile % GRID_W)[:, None]) ** 2
    w = torch.exp(-d2.float() / (2 * sigma * sigma))
    return w / w.sum(1, keepdim=True)


def run_epoch(model, loader, device, opt=None, sched=None, wait_weight=0.3, tile_sigma=1.0):
    train = opt is not None
    model.train(train)
    tot = {"loss": 0.0, "card_acc": 0.0, "play_acc": 0.0, "place_top1": 0.0, "place_top5": 0.0, "place_dist": 0.0}
    n = n_play = 0
    heat = torch.zeros(GRID_H * GRID_W)
    cw = torch.ones(WAIT + 1, device=device)
    cw[WAIT] = wait_weight
    for arena, cards, elixir, card, tile in loader:
        arena, cards, elixir, card, tile = (t.to(device) for t in (arena, cards, elixir, card, tile))
        with torch.set_grad_enabled(train), torch.autocast(device.type, enabled=device.type == "cuda"):
            card_logits, place_logits, _ = model(arena, cards, elixir)
            loss_card = F.cross_entropy(card_logits.float(), card, weight=cw)
            play = card != WAIT
            if play.any():
                pl = place_logits[play, card[play]].flatten(1).float()           # selected card's map
                loss_place = F.cross_entropy(pl, tile_targets(tile[play], tile_sigma))
            else:
                pl, loss_place = None, torch.zeros((), device=device)
            loss = loss_card + loss_place
        if train:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sched is not None:
                sched.step()

        b = card.shape[0]
        n += b
        tot["loss"] += loss.item() * b
        tot["card_acc"] += (card_logits.argmax(1) == card).sum().item()
        if pl is not None:
            k = int(play.sum())
            n_play += k
            tot["play_acc"] += (card_logits[play].argmax(1) == card[play]).sum().item()
            top5 = pl.topk(5, 1).indices
            tot["place_top1"] += (top5[:, 0] == tile[play]).sum().item()
            tot["place_top5"] += (top5 == tile[play][:, None]).any(1).sum().item()
            pr, pc = top5[:, 0] // GRID_W, top5[:, 0] % GRID_W
            tr, tc = tile[play] // GRID_W, tile[play] % GRID_W
            tot["place_dist"] += torch.sqrt(((pr - tr) ** 2 + (pc - tc) ** 2).float()).sum().item()
            if not train:
                heat += pl.softmax(1).sum(0).cpu()
    out = {"loss": tot["loss"] / max(n, 1), "card_acc": tot["card_acc"] / max(n, 1)}
    for k in ("play_acc", "place_top1", "place_top5", "place_dist"):
        out[k] = tot[k] / max(n_play, 1)
    return out, (heat / max(heat.sum(), 1e-9)).view(GRID_H, GRID_W)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--only-wins", action="store_true", help="clone only matches you won")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pattern", default="teacher2_*.npz,video_*.npz",
                    help="comma-separated globs of match shards; 15%% of these are held out for validation")
    ap.add_argument("--extra-train", default="teacher_*.npz",
                    help="globs used for training only (never validation): the weaker v1 teacher's matches")
    ap.add_argument("--tile-sigma", type=float, default=1.0, help="Gaussian placement target width in tiles (0 = one-hot)")
    args = ap.parse_args()

    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    if len(match_files(args.pattern)) < 2:
        raise SystemExit("Need at least 2 recorded matches in data/matches (run record.py).")
    train_files, val_files = heldout_split(args.pattern, args.val_frac, args.seed)   # same split as evaluate_offline.py
    extra = [f for f in match_files(args.extra_train) if f not in val_files] if args.extra_train else []
    train_ds = MatchDataset(train_files + extra, only_wins=args.only_wins, seed=args.seed,
                            result_weight={1: 3.0, 0: 1.0, -1: 0.5})
    val_ds = MatchDataset(val_files, augment=False, seed=args.seed + 1)
    print(f"train: {len(train_ds)} ticks ({train_ds.n_actions()} plays) | val: {len(val_ds)} ticks ({val_ds.n_actions()} plays)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CRNet().to(device)                                   # blank random weights
    print(f"CRNet params: {count_params(model) / 1e6:.2f}M on {device}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * max(1, -(-len(train_ds) // args.bs)))

    tl = DataLoader(train_ds, args.bs, shuffle=True, num_workers=0, drop_last=False)   # no pinned async copies: cuDNN stream-mismatch crash
    vl = DataLoader(val_ds, args.bs, shuffle=False, num_workers=0)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for ep in range(1, args.epochs + 1):
        tr, _ = run_epoch(model, tl, device, opt, sched, tile_sigma=args.tile_sigma)
        va, heat = run_epoch(model, vl, device, tile_sigma=args.tile_sigma)
        row = {"stage": "bc", "epoch": ep, **{f"train_{k}": v for k, v in tr.items()},
               **{f"val_{k}": v for k, v in va.items()}, "heatmap": heat.numpy().round(5).tolist()}
        append(METRICS, row)
        save_ckpt(CKPT_DIR / f"bc_epoch_{ep:03d}.pt", model, ep, {k: v for k, v in row.items() if k != "heatmap"})
        if va["loss"] < best:
            best = va["loss"]
            save_ckpt(CKPT_DIR / "bc_best.pt", model, ep, {"val_loss": best})
        print(f"ep {ep:3d} | loss {tr['loss']:.3f}/{va['loss']:.3f} | card acc {va['card_acc']:.2%} "
              f"| play acc {va['play_acc']:.2%} | tile top1 {va['place_top1']:.2%} top5 {va['place_top5']:.2%} "
              f"| tile err {va['place_dist']:.2f}")


if __name__ == "__main__":
    main()
