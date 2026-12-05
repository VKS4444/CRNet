"""RL maths against hand computations: GAE returns, masked log-probs, PPO update, Wilson intervals."""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest
import torch

from crbot.agent import Step
from crbot.config import N_CARDS, WAIT
from crbot.model import CRNet
from evaluate import wilson
from train_rl import compute_returns, policy_logp, ppo_update


def step(value, reward=0.0, elixir=5.0, card=WAIT):
    return Step(np.zeros((9, 128, 72), np.uint8), np.zeros((4, 3, 40, 32), np.uint8), elixir,
                np.ones(N_CARDS + 1, bool), card, -1 if card == WAIT else 100, -1.0, value, reward)


def test_gae_matches_hand_computation():
    g, lam = 0.9, 0.8
    steps = [step(0.5, reward=0.2, card=0), step(0.1, reward=-0.4, card=1)]
    adv, ret, rewards = compute_returns(steps, "win", gamma=g, lam=lam, leak_penalty=0.0, damage_scale=1.0)
    r0, r1 = 0.2, -0.4 + 1.0                              # terminal +1 for the win lands on the last step
    d1 = r1 + g * 0.0 - 0.1
    d0 = r0 + g * 0.1 - 0.5
    assert rewards.tolist() == pytest.approx([r0, r1])
    assert adv.tolist() == pytest.approx([d0 + g * lam * d1, d1], rel=1e-5)
    assert ret.tolist() == pytest.approx([adv[0] + 0.5, adv[1] + 0.1], rel=1e-5)


def test_elixir_leak_is_penalised_only_when_waiting_at_full():
    steps = [step(0.0, elixir=10.0), step(0.0, elixir=10.0, card=2), step(0.0, elixir=4.0)]
    _, _, rewards = compute_returns(steps, "draw", leak_penalty=0.01)
    assert rewards.tolist() == pytest.approx([-0.01, 0.0, 0.0])


def test_policy_logp_respects_mask_and_wait():
    cl = torch.zeros(2, N_CARDS + 1)
    pl = torch.zeros(2, N_CARDS, 32, 18)
    mask = torch.tensor([[True, False, True, True, True]] * 2)
    lp, ent, logp_c = policy_logp(cl, pl, mask, torch.tensor([WAIT, 0]), torch.tensor([-1, 5]))
    assert lp[0].item() == pytest.approx(math.log(1 / 4))                  # 4 allowed actions, uniform
    assert lp[1].item() == pytest.approx(math.log(1 / 4) + math.log(1 / 576))
    assert logp_c[0, 1].item() < -1e8                                     # masked slot has no mass
    assert ent[0].item() == pytest.approx(math.log(4), rel=1e-5)


def test_ppo_update_runs_and_changes_weights():
    torch.manual_seed(0)
    model = CRNet()
    ref = copy.deepcopy(model).eval()
    before = [p.detach().clone() for p in model.parameters()]
    rng = np.random.default_rng(0)
    steps = [Step(rng.integers(0, 255, (9, 128, 72), dtype=np.uint8), rng.integers(0, 255, (4, 3, 40, 32), dtype=np.uint8),
                  5.0, np.ones(N_CARDS + 1, bool), int(i % 5), 100 if i % 5 != WAIT else -1, -1.5, 0.0, 0.1)
             for i in range(8)]
    adv, ret, _ = compute_returns(steps, "win")
    stats = ppo_update(model, ref, torch.optim.Adam(model.parameters(), 1e-3), (steps, adv, ret), "cpu", epochs=1, mb=8)
    assert all(np.isfinite(list(stats.values())))
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))


def test_wilson_interval():
    lo, hi = wilson(9, 17)
    assert (round(lo, 3), round(hi, 3)) == (0.31, 0.738)
    assert wilson(0, 0) == (0.0, 1.0)
    lo, hi = wilson(10, 10)
    assert hi == 1.0 and 0.69 < lo < 0.73
