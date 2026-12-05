"""Real-time agent loop: screen -> CRNet -> tap, shared by play / RL / evaluate."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch

from .config import GRID_W, N_CARDS, Config
from .infer import FastPolicy
from .model import WAIT, CRNet
from .runlog import LIVE, RUNS, write_atomic
from .storage import confirm_training, restart_match, sit_out  # noqa: F401
from .towers import TowerTracker
from .vision import Vision, tile_to_screen

LIVE_FRAME = RUNS / "live_frame.jpg"


@dataclass
class Step:
    arena: np.ndarray
    cards: np.ndarray
    elixir: float
    mask: np.ndarray          # (5,) bool: allowed card actions
    card: int
    tile: int
    logp: float
    value: float
    reward: float = 0.0


@dataclass
class MatchLog:
    result: str | None = None
    steps: list = field(default_factory=list)
    plays: int = 0
    duration: float = 0.0
    crowns: tuple = (0, 0)


class Agent:
    def __init__(self, cfg: Config, model: CRNet, device, mode: str = "greedy", temperature: float = 1.0):
        self.cfg, self.model, self.device = cfg, model.eval(), device
        self.mode, self.temperature = mode, temperature
        self.policy = FastPolicy(model, device)                    # CUDA Graph replay on GPU (~1.5 ms/forward)
        # CUDA warm-up so the first real decision isn't ~2.5 s late
        from .config import CARD_H, CARD_W, FRAME_STACK, OBS_H, OBS_W
        from .vision import Observation
        dummy = Observation(np.zeros((3 * FRAME_STACK, OBS_H, OBS_W), np.uint8),
                            np.zeros((N_CARDS, 3, CARD_H, CARD_W), np.uint8), 5.0)
        for _ in range(3):
            self.decide(dummy)

    def action_mask(self, elixir: float) -> np.ndarray:
        m = np.ones(N_CARDS + 1, bool)
        for i, cost in enumerate(self.cfg.card_costs[:N_CARDS]):
            if cost and elixir + 0.05 < cost:
                m[i] = False
        return m

    @torch.inference_mode()
    def decide(self, obs):
        # one device->host copy, then the small post-processing runs on CPU (no extra GPU launches/syncs)
        card_logits, place_logits, value = (x.float().cpu() for x in self.policy(obs.arena, obs.cards, obs.elixir))
        mask = self.action_mask(obs.elixir)
        logits = card_logits[0] / self.temperature
        logits[~torch.from_numpy(mask)] = -1e9
        probs = logits.softmax(0)
        place = place_logits[0].flatten(1)                     # (4, 576)

        if self.mode == "sample":
            card = int(torch.multinomial(probs, 1))
            tile = int(torch.multinomial((place[card] / self.temperature).softmax(0), 1)) if card != WAIT else -1
        else:                                                           # greedy w/ confidence gate
            best = int(probs[:N_CARDS].argmax())
            card = best if probs[best] >= self.cfg.min_play_prob else WAIT
            tile = int(place[card].argmax()) if card != WAIT else -1

        logp = float(torch.log(probs[card] + 1e-9))
        if card != WAIT:
            logp += float(place[card].log_softmax(0)[tile])
        show = card if card != WAIT else int(probs[:N_CARDS].argmax())
        heat = place[show].softmax(0).view(-1, GRID_W).cpu().numpy()
        return card, tile, logp, float(value[0]), mask, probs.cpu().numpy(), heat

    # ---------------------------------------------------------------- match
    def play_match(self, adb, vision: Vision, wait_start: float = 120, keep_traj: bool = False,
                   on_step=None) -> MatchLog:
        log = MatchLog()
        t_end = time.time() + wait_start
        while not vision.in_battle(adb.screenshot()):
            if time.time() > t_end:
                return log
            time.sleep(0.5)
        if not confirm_training(adb, vision):          # SAFETY: never play against real players
            print('!! opponent is not a Training Camp "Trainer" - refusing to play this match', flush=True)
            sit_out(adb, vision)
            log.result = "not_training"
            return log
        vision.reset()
        towers = TowerTracker()
        hp_prev = dict(towers.hp)
        dt, start, last_battle = 1.0 / self.cfg.decision_hz, time.time(), time.time()
        while True:
            t0 = time.time()
            img = adb.screenshot()
            if not vision.in_battle(img):
                log.result = vision.match_result(img)
                if log.result or t0 - last_battle > 8:
                    break
                time.sleep(0.3)
                continue
            last_battle = t0
            obs = vision.observe(img)
            hp_now = towers.update(img)
            if keep_traj and log.steps:                # dense reward: tower damage dealt - taken
                log.steps[-1].reward += towers.reward_delta(hp_prev, hp_now)
            hp_prev = hp_now
            card, tile, logp, value, mask, probs, heat = self.decide(obs)
            if card != WAIT:
                r, c = divmod(tile, GRID_W)
                adb.play_card(tuple(self.cfg.card_slots[card]), tile_to_screen(self.cfg, c, r))
                log.plays += 1
            if keep_traj:
                log.steps.append(Step(obs.arena, obs.cards, obs.elixir, mask, card, tile, logp, value))
            publish_live(img, self.cfg, obs.elixir, probs, card, tile, heat, value, time.time() - start)
            if on_step:
                on_step(obs, card, tile)
            time.sleep(max(0.0, dt - (time.time() - t0)))
        for _ in range(12):                       # wait for the results screen
            if log.result:
                break
            time.sleep(0.5)
            log.result = vision.match_result(adb.screenshot())
        if log.result not in ("win", "loss"):
            log.result = towers.result()             # banner unreadable: count crowns from the towers
        log.crowns = towers.crowns()
        log.duration = time.time() - start
        return log


def publish_live(*args, **kwargs):
    """Dashboard output is best-effort: it must never interrupt a match."""
    try:
        _publish_live(*args, **kwargs)
    except Exception as e:  # noqa: BLE001 - a dashboard hiccup must not end a match
        logging.getLogger(__name__).debug("live publish skipped: %s", e)


def _publish_live(img, cfg, elixir, probs, card, tile, heat, value, t_match, mode="crnet"):
    x0, y0, x1, y1 = cfg.arena
    h, w = img.shape[:2]
    arena = img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
    arena = cv2.resize(arena, (270, 480), interpolation=cv2.INTER_AREA)
    LIVE_FRAME.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(LIVE_FRAME), cv2.cvtColor(arena, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 70])
    write_atomic(LIVE, {
        "t": time.time(), "mode": mode, "t_match": round(t_match, 1), "elixir": elixir, "value": round(value, 3),
        "probs": [round(float(p), 4) for p in probs], "card": card, "tile": tile,
        "heatmap": np.round(heat, 5).tolist(),
    })


