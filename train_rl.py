"""Stage 2 - reinforcement learning (PPO) in live Training Camp matches.

Starts from the behaviour-cloned checkpoint and keeps improving by playing:
each update = `--matches-per-update` real matches, then a PPO step.
Reward: +1 win / -1 loss / 0 draw at the end, small penalty for leaking elixir
at 10. A KL anchor to the BC policy stops the agent from forgetting what it
learnt from you while it explores.

  python train_rl.py --init runs/ckpt/bc_best.pt --updates 40
"""
from __future__ import annotations

import argparse
import copy
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from crbot.config import load_config
from crbot.model import WAIT, load_ckpt, save_ckpt
from crbot.runlog import CKPT_DIR, METRICS, WINRATE, append

RESULT_REWARD = {"win": 1.0, "loss": -1.0, "draw": 0.0}


def compute_returns(steps, result, gamma=0.995, lam=0.95, leak_penalty=0.005, damage_scale=0.5):
    """Reward = damage_scale * (tower HP fraction dealt - taken) each tick (from play_match)
    + leak penalty at full elixir + terminal win/loss."""
    rewards = np.array([damage_scale * s.reward - (leak_penalty if (s.elixir >= 9.9 and s.card == WAIT) else 0.0)
                        for s in steps], np.float32)
    rewards[-1] += RESULT_REWARD.get(result, 0.0)
    values = np.array([s.value for s in steps] + [0.0], np.float32)
    adv, gae = np.zeros(len(steps), np.float32), 0.0
    for t in reversed(range(len(steps))):
        delta = rewards[t] + gamma * values[t + 1] - values[t]
        gae = delta + gamma * lam * gae
        adv[t] = gae
    return adv, adv + values[:-1], rewards


def policy_logp(card_logits, place_logits, mask, card, tile):
    cl = card_logits.float().masked_fill(~mask, -1e9)
    logp_c = cl.log_softmax(1)
    lp = logp_c.gather(1, card[:, None]).squeeze(1)
    play = card != WAIT
    idx = torch.where(play, card, torch.zeros_like(card))
    pl = place_logits.float()[torch.arange(len(card)), idx].flatten(1).log_softmax(1)
    lp = lp + torch.where(play, pl.gather(1, tile.clamp(min=0)[:, None]).squeeze(1), torch.zeros_like(lp))
    entropy = -(logp_c.exp() * logp_c.clamp(min=-30)).sum(1)
    return lp, entropy, logp_c


def ppo_update(model, ref_model, opt, batch, device, epochs=3, mb=64, clip=0.2, vf=0.5, ent=0.01, kl=0.05):
    steps, adv, ret = batch
    n = len(steps)
    t = lambda xs, dt=None: torch.as_tensor(np.stack(xs), dtype=dt)
    arena, cards = t([s.arena for s in steps]), t([s.cards for s in steps])
    elixir = t([s.elixir for s in steps], torch.float32)
    mask = t([s.mask for s in steps], torch.bool)
    card, tile = t([s.card for s in steps], torch.long), t([s.tile for s in steps], torch.long)
    old_logp = t([s.logp for s in steps], torch.float32)
    adv = torch.as_tensor(adv)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    ret = torch.as_tensor(ret)
    model.eval()            # BN/dropout frozen so log-probs match the ones taken during play
    stats = {"pi_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "kl_bc": 0.0, "clipfrac": 0.0}
    k = 0
    for _ in range(epochs):
        for idx in torch.randperm(n).split(mb):
            g = lambda x: x[idx].to(device)
            cl, pl, v = model(g(arena), g(cards), g(elixir))
            logp, entropy, logp_c = policy_logp(cl, pl, g(mask), g(card), g(tile))
            ratio = (logp - g(old_logp)).exp()
            a = g(adv)
            pi_loss = -torch.min(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a).mean()
            v_loss = F.mse_loss(v.float(), g(ret))
            with torch.no_grad():
                ref_cl, _, _ = ref_model(g(arena), g(cards), g(elixir))
                ref_p = ref_cl.float().masked_fill(~g(mask), -1e9).softmax(1)
            kl_bc = (ref_p * (ref_p.clamp(min=1e-9).log() - logp_c)).sum(1).mean()
            loss = pi_loss + vf * v_loss - ent * entropy.mean() + kl * kl_bc
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
            k += 1
            stats["pi_loss"] += pi_loss.item(); stats["v_loss"] += v_loss.item()
            stats["entropy"] += entropy.mean().item(); stats["kl_bc"] += kl_bc.item()
            stats["clipfrac"] += ((ratio - 1).abs() > clip).float().mean().item()
    return {k_: v_ / max(k, 1) for k_, v_ in stats.items()}


def main():
    from crbot.adb import ADB
    from crbot.agent import Agent, restart_match
    from crbot.vision import Vision

    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="BC checkpoint to start from")
    ap.add_argument("--updates", type=int, default=40)
    ap.add_argument("--matches-per-update", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--temperature", type=float, default=1.0)
    args = ap.parse_args()

    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_ckpt(args.init, device)
    ref = copy.deepcopy(model).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    bc_epochs = torch.load(args.init, map_location="cpu", weights_only=False).get("epoch", 0)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    agent = Agent(cfg, model, device, mode="sample", temperature=args.temperature)
    adb, vision = ADB(cfg), Vision(cfg)
    recent = deque(maxlen=20)
    print("Start a Training Camp match in BlueStacks; later ones are restarted automatically.")
    try:
        for u in range(1, args.updates + 1):
            all_steps, all_adv, all_ret, results = [], [], [], []
            while len(results) < args.matches_per_update:
                log = agent.play_match(adb, vision, wait_start=180, keep_traj=True)
                if log.steps:
                    adv, ret, _ = compute_returns(log.steps, log.result)
                    all_steps += log.steps; all_adv.append(adv); all_ret.append(ret)
                    results.append(log.result)
                    if log.result in RESULT_REWARD:
                        recent.append(log.result == "win")
                    print(f"  match: {log.result} plays={log.plays} steps={len(log.steps)}", flush=True)
                if log.result == "not_training" or not restart_match(adb, cfg, vision):
                    raise SystemExit("stopped: not a Training Camp match / could not restart safely")
            stats = ppo_update(model, ref, opt, (all_steps, np.concatenate(all_adv), np.concatenate(all_ret)), device)
            wr = float(np.mean(recent)) if recent else None
            row = {"stage": "rl", "epoch": bc_epochs + u, "update": u, "win_rate": wr,
                   "results": results, **stats}
            append(METRICS, row)
            path = CKPT_DIR / f"rl_update_{u:03d}.pt"
            save_ckpt(path, model, bc_epochs + u, row)
            save_ckpt(CKPT_DIR / "rl_latest.pt", model, bc_epochs + u, row)
            if wr is not None:
                append(WINRATE, {"ckpt": path.name, "epoch": bc_epochs + u, "stage": "rl", "win_rate": wr,
                                 "matches": len(recent)})
            print(f"update {u}: rolling win rate {wr} | " + " ".join(f"{k}={v:.3f}" for k, v in stats.items()))
    finally:
        adb.close()


if __name__ == "__main__":
    main()
