"""Offline end-to-end check (no emulator): synthetic screens + matches through
vision -> dataset -> BC training -> live decision -> PPO update -> dashboard API.

  python smoke_test.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

tmp = Path(tempfile.mkdtemp(prefix="crbot_smoke_"))
os.environ["CRBOT_ROOT"] = str(tmp)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from crbot.agent import Agent, publish_live  # noqa: E402
from crbot.config import GRID_W, load_config  # noqa: E402
from crbot.dataset import DATA_DIR, save_match  # noqa: E402
from crbot.model import WAIT, CRNet, count_params, load_ckpt  # noqa: E402
from crbot.runlog import CKPT_DIR, LIVE, METRICS, read  # noqa: E402
from crbot.vision import Vision, screen_to_tile, tile_to_screen  # noqa: E402
from train_rl import compute_returns, ppo_update  # noqa: E402

cfg = load_config()
rng = np.random.default_rng(0)

# 1) vision on a synthetic 720x1280 screen with 7/10 elixir drawn in
img = rng.integers(0, 80, (1280, 720, 3), dtype=np.uint8)
x0, y0, x1, y1 = cfg.elixir_bar
img[int(y0 * 1280):int(y1 * 1280), int(x0 * 720):int(x1 * 720)] = (4, 54, 123)         # empty elixir
hx0, hy0, hx1, hy1 = cfg.hand_panel
img[int(hy0 * 1280):int(hy1 * 1280), int(hx0 * 720):int(hx1 * 720)] = (9, 89, 153)    # blue hand panel
img[int(y0 * 1280):int(y1 * 1280), int(x0 * 720):int((x0 + 0.7 * (x1 - x0)) * 720)] = (220, 40, 230)
v = Vision(cfg)
obs = v.observe(img)
assert obs.arena.shape == (9, 128, 72) and obs.cards.shape == (4, 3, 40, 32), (obs.arena.shape, obs.cards.shape)
assert abs(obs.elixir - 7.0) <= 0.2, obs.elixir
assert v.in_battle(img)
for c, r in [(0, 0), (9, 20), (17, 31)]:
    assert screen_to_tile(cfg, *tile_to_screen(cfg, c, r)) == (c, r)
print(f"[ok] vision: elixir read {obs.elixir}, tile mapping round-trips")

# 2) model size + forward
m = CRNet()
n = count_params(m)
assert n < 10_000_000
cl, pl, val = m(torch.as_tensor(obs.arena[None]), torch.as_tensor(obs.cards[None]), torch.tensor([obs.elixir]))
assert cl.shape == (1, 5) and pl.shape == (1, 4, 32, 18) and val.shape == (1,)
print(f"[ok] CRNet: {n / 1e6:.2f}M params (< 10M)")

# 3) synthetic "expert": when a red blob crosses the bridge on the left, play card 0 at a fixed
#    defensive tile on that side; otherwise wait. BC should learn this from pixels.
def make_match(n_ticks=160):
    frames, cards, elix, card, tile = [], [], [], [], []
    for _ in range(n_ticks):
        f = rng.integers(0, 40, (3, 128, 72), dtype=np.uint8)
        threat = rng.random() < 0.3
        side = int(rng.integers(0, 2))
        if threat:
            cx = 14 if side == 0 else 54
            f[0, 60:72, cx:cx + 6] = 255
        frames.append(f)
        cards.append(rng.integers(0, 255, (4, 3, 40, 32), dtype=np.uint8))
        elix.append(float(rng.integers(0, 11)))
        if threat:
            card.append(0); tile.append(22 * GRID_W + (4 if side == 0 else 13))
        else:
            card.append(WAIT); tile.append(-1)
    return frames, cards, elix, card, tile

for i in range(6):
    save_match(DATA_DIR / f"syn_{i}.npz", *make_match(), result=1 if i % 2 else -1)
t0 = time.time()
r = subprocess.run([sys.executable, "train_bc.py", "--epochs", "6", "--bs", "32", "--lr", "1e-3"],
                   env={**os.environ}, capture_output=True, text=True)
print(r.stdout[-1500:])
assert r.returncode == 0, r.stderr[-3000:]
rows = read(METRICS)
assert len(rows) == 6 and len(rows[-1]["heatmap"]) == 32
print(f"[ok] BC training: 6 epochs in {time.time() - t0:.0f}s, final val tile top-5 {rows[-1]['val_place_top5']:.0%}, "
      f"play acc {rows[-1]['val_play_acc']:.0%}")

# 4) live decision + dashboard state
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = load_ckpt(CKPT_DIR / "bc_best.pt", device)
agent = Agent(cfg, model, device, "sample")
t0 = time.perf_counter()
card, tile, logp, value, mask, probs, heat = agent.decide(obs)
lat = (time.perf_counter() - t0) * 1000
publish_live(img, cfg, obs.elixir, probs, card, tile, heat, value, 12.0)
assert LIVE.exists() and heat.shape == (32, 18)
print(f"[ok] live decision in {lat:.1f} ms on {device} -> card={card} tile={tile}")

# 5) PPO update on a fake trajectory
from crbot.agent import Step  # noqa: E402

steps = []
for _ in range(40):
    c, t_, lp, vv, mk, _, _ = agent.decide(obs)
    steps.append(Step(obs.arena, obs.cards, obs.elixir, mk, c, t_, lp, vv))
adv, ret, _ = compute_returns(steps, "win")
ref = load_ckpt(CKPT_DIR / "bc_best.pt", device).eval()
opt = torch.optim.Adam(model.parameters(), lr=5e-5)
stats = ppo_update(model, ref, opt, (steps, adv, ret), device, epochs=1, mb=16)
assert all(np.isfinite(list(stats.values())))
print("[ok] PPO update: " + " ".join(f"{k}={v:.3f}" for k, v in stats.items()))

# 6) dashboard API
from dashboard import app  # noqa: E402

c = app.test_client()
assert c.get("/").status_code == 200
assert c.get("/api/live").get_json().get("heatmap")
assert len(c.get("/api/metrics").get_json()["metrics"]) == 6
assert c.get("/frame.jpg").status_code == 200
print(f"[ok] dashboard endpoints\nAll smoke tests passed. (artifacts in {tmp})")
