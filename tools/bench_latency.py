"""Latency budget of one decision tick, without an emulator.

  python tools/bench_latency.py                 # CPU, plus CUDA if available -> runs/latency.json
  python tools/bench_latency.py --device cpu --iters 30

Measures, on a synthetic 450x800 battle screen:
  vision   - Vision.observe(): arena downscale + frame stack + 4 card crops + elixir read
  model    - one CRNet forward pass (batch 1): eager, and replayed as a CUDA Graph on GPU
  decide   - Agent.decide(): forward + action mask + greedy pick + heatmap for the dashboard (what live play runs)
The agent decides at 2 Hz (500 ms per tick), so vision + decide must stay well under that.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))   # run from tools/: make crbot importable

import argparse
import json
import platform
import time

import numpy as np
import torch

from crbot.agent import Agent
from crbot.config import ROOT, Config
from crbot.infer import FastPolicy
from crbot.model import CRNet, count_params
from crbot.vision import Vision


def timeit(fn, iters: int, sync=lambda: None) -> dict:
    for _ in range(3):                                        # warm-up (cuDNN autotune, caches)
        fn()
    sync()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append((time.perf_counter() - t0) * 1000)
    ts = np.array(ts)
    return {"mean_ms": round(float(ts.mean()), 2), "p50_ms": round(float(np.median(ts)), 2),
            "p95_ms": round(float(np.percentile(ts, 95)), 2)}


def screen(cfg: Config) -> np.ndarray:
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (800, 450, 3), dtype=np.uint8)
    h, w = img.shape[:2]
    x0, y0, x1, y1 = cfg.hand_panel
    img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = (9, 89, 153)
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--iters", type=int, default=100)
    args = ap.parse_args()
    devices = ["cpu", "cuda"] if args.device == "auto" else [args.device]
    devices = [d for d in devices if d == "cpu" or torch.cuda.is_available()]

    cfg = Config()
    img = screen(cfg)
    vision = Vision(cfg)
    obs = vision.observe(img)
    out = {"python": platform.python_version(), "torch": torch.__version__, "cpu": platform.processor(),
           "params": count_params(CRNet()), "decision_budget_ms": 1000 / cfg.decision_hz,
           "vision": timeit(lambda: vision.observe(img), args.iters)}
    for dev in devices:
        torch.manual_seed(0)
        model = CRNet().to(dev).eval()
        sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
        eager = FastPolicy(model, dev, use_graph=False)
        out[dev] = {"model_eager": timeit(lambda p=eager: p(obs.arena, obs.cards, obs.elixir), args.iters, sync)}
        if dev == "cuda":
            graph = FastPolicy(model, dev, use_graph=True)
            out[dev]["model_cuda_graph"] = timeit(lambda p=graph: p(obs.arena, obs.cards, obs.elixir), args.iters, sync)
        agent = Agent(cfg, model, dev)
        out[dev]["decide"] = timeit(lambda agent=agent: agent.decide(obs), args.iters, sync)
        if dev == "cuda":
            out[dev]["gpu"] = torch.cuda.get_device_name(0)
    (ROOT / "runs").mkdir(parents=True, exist_ok=True)
    (ROOT / "runs" / "latency.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    for dev in devices:
        total = out["vision"]["p95_ms"] + out[dev]["decide"]["p95_ms"]
        print(f"{dev}: vision + decide p95 = {total:.1f} ms of a {out['decision_budget_ms']:.0f} ms tick")


if __name__ == "__main__":
    main()
