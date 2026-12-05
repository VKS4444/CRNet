"""Turn a recorded gameplay video into imitation-learning shards (same format as teacher matches).

A video has no action log, so plays are inferred from what the game itself shows:
* WHICH card: a hand slot turns from a card into the empty brown slot for a moment.
* WHERE: the purple "-N elixir" marker the game draws at the deploy point
  (only for the player's own cards), found as a NEW magenta blob in the arena.
* WHEN: the decision tick is the last 2 Hz tick before the slot emptied, so the
  observation still shows the card in hand, as it would be when the agent decides.

The phone screen is cropped out of the (pillarboxed) video and resized to the
450x800 emulator layout, then read with the same Vision code the live agent uses.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import GRID_H, GRID_W, WAIT, Config, ffmpeg_path
from .vision import Vision

FFMPEG = ffmpeg_path()
FPS = 10                                  # analysis rate; decisions are recorded at cfg.decision_hz
W, H = 450, 800


def probe_box(video: str, at: float = 120.0) -> tuple[int, int, int, int]:
    """(x, y, w, h) of the non-black game area, from a frame `at` seconds in."""
    out = subprocess.run([FFMPEG, "-loglevel", "error", "-ss", str(at), "-i", video, "-frames:v", "1",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    info = subprocess.run([FFMPEG, "-hide_banner", "-i", video], capture_output=True, text=True).stderr
    import re
    vw, vh = map(int, re.search(r"Video:.*?(\d{3,4})x(\d{3,4})", info).groups())
    img = np.frombuffer(out, np.uint8)[: vw * vh * 3].reshape(vh, vw, 3)
    cols = np.where(img.max(axis=(0, 2)) > 40)[0]
    rows = np.where(img.max(axis=(1, 2)) > 40)[0]
    x0, x1, y0, y1 = int(cols[0]), int(cols[-1]) + 1, int(rows[0]), int(rows[-1]) + 1
    return x0, y0, x1 - x0, y1 - y0


def frames(video: str, box) -> iter[np.ndarray]:
    x, y, w, h = box
    cmd = [FFMPEG, "-loglevel", "error", "-i", video, "-an",
           "-vf", f"fps={FPS},crop={w}:{h}:{x}:{y},scale={W}:{H}:flags=bicubic",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=W * H * 3 * 4)
    n = W * H * 3
    try:
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            yield np.frombuffer(buf, np.uint8).reshape(H, W, 3)
    finally:
        p.kill()


# ------------------------------------------------------------------ per-frame readings
def slot_states(crops: np.ndarray) -> list[str]:
    """'card' | 'empty' | 'other' for each (3,H,W) hand crop."""
    out = []
    for c in crops.astype(np.float32):
        r, g, b = c.reshape(3, -1).mean(1)
        sd = c.std()
        if sd > 40:
            out.append("card")
        elif sd < 32 and r > g > b and r - b > 25:          # brown wooden slot
            out.append("empty")
        else:
            out.append("other")
    return out


_LABEL_K = np.ones(5) / 5                                   # a card-name label is a few tiles wide


def _label_width_smooth(row: np.ndarray) -> np.ndarray:
    return np.convolve(row, _LABEL_K, "same")


def label_grid(img: np.ndarray, cfg: Config) -> np.ndarray:
    """(GRID_H, GRID_W) count of bright-white pixels per arena tile: the card-name label
    ("Goblins / lvl 1") the game prints over the deploy point."""
    x0, y0, x1, y1 = cfg.arena
    a = img[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)].astype(np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    m = ((r > 225) & (g > 225) & (b > 225)).astype(np.float32)
    ah, aw = m.shape
    m = m[: ah // GRID_H * GRID_H, : aw // GRID_W * GRID_W]
    return m.reshape(GRID_H, ah // GRID_H, GRID_W, aw // GRID_W).sum((1, 3))


def grass_share(img: np.ndarray) -> float:
    p = img[int(0.45 * H):int(0.70 * H), int(0.15 * W):int(0.85 * W)].astype(np.int16)
    return float(((p[..., 1] > p[..., 2] + 40) & (p[..., 1] > 100)).mean())     # yellow-green grass


@dataclass
class Segment:
    t0: float
    frames: list = field(default_factory=list)       # 2 Hz ticks: (t, arena, cards, elixir)
    plays: list = field(default_factory=list)        # (t_decision, slot, tile)


def extract(video: str, cfg: Config, verbose: bool = True, debug_dir: Path | None = None) -> list[dict]:
    vision = Vision(cfg)
    box = probe_box(video)
    if verbose:
        print(f"game area {box}", flush=True)
    step = max(1, round(FPS / cfg.decision_hz))
    segs: list[Segment] = []
    seg, last_battle = None, -99.0
    hist: list = []                                   # recent (t, states, magenta grid)
    pending: list = []                                # plays waiting for their marker: (t_empty, slot, base grid)
    for i, img in enumerate(frames(video, box)):
        t = i / FPS
        crops = vision.card_crops(img)
        st = slot_states(crops)
        battle = st.count("other") == 0 and grass_share(img) > 0.35
        if battle:
            if seg is None or t - last_battle > 3.0:
                seg = Segment(t0=t); segs.append(seg); hist.clear(); pending.clear()
            last_battle = t
        if seg is None or t - last_battle > 0:        # not in a battle on this frame
            continue
        mg = label_grid(img, cfg)
        if i % step == 0:
            seg.frames.append((t, vision.arena_frame(img), crops, vision.elixir(img)))
        # a slot that was a card for the last 0.3 s and is empty now -> a play from that slot
        if len(hist) >= 3:
            for s in range(4):
                if st[s] == "empty" and all(h[1][s] == "card" for h in hist[-3:]):
                    pending.append((t, s, hist[-3][2]))
        # resolve pending plays: the marker appears within ~1 s at the deploy point
        still = []
        for (te, s, base) in pending:
            new = np.clip(mg - base, 0, None)
            new[:, -1] = 0                                          # elixir x2 / crown counters on the edge
            sm = np.apply_along_axis(_label_width_smooth, 1, new)
            if sm.max() >= 4:
                r, c = np.unravel_index(int(np.argmax(sm)), sm.shape)
                seg.plays.append((te, s, int(min(r + 2, GRID_H - 1)) * GRID_W + int(c)))   # label floats ~2 tiles above
                if debug_dir is not None:
                    _debug(debug_dir, img, cfg, len(sum((g.plays for g in segs), [])), s, r + 1, c, t)
            elif t - te < 1.2:
                still.append((te, s, base))
        pending = still
        hist = (hist + [(t, st, mg)])[-10:]
    out = []
    for g in segs:
        if len(g.frames) < 60 or not g.plays:          # < 30 s of battle: menus / clips, not a match
            continue
        ts = np.array([f[0] for f in g.frames])
        card = np.full(len(ts), WAIT, np.int64); tile = np.full(len(ts), -1, np.int64)
        for (te, s, tl) in g.plays:
            k = int(np.searchsorted(ts, te - 0.15)) - 1     # last tick before the slot emptied
            if k >= 0 and card[k] == WAIT:
                card[k], tile[k] = s, tl
        out.append(dict(t0=g.t0, t1=float(ts[-1]),
                        frames=np.stack([f[1] for f in g.frames]), cards=np.stack([f[2] for f in g.frames]),
                        elixir=np.array([f[3] for f in g.frames], np.float32), card=card, tile=tile))
        if verbose:
            print(f"  match {g.t0:6.1f}s-{ts[-1]:6.1f}s: {len(ts)} ticks, {int((card != WAIT).sum())} plays", flush=True)
    return out


def _debug(d: Path, img, cfg, n, slot, row, col, t):
    import cv2
    d.mkdir(parents=True, exist_ok=True)
    x0, y0, x1, y1 = cfg.arena
    cx = int((x0 + (col + 0.5) / GRID_W * (x1 - x0)) * W)
    cy = int((y0 + (row + 0.5) / GRID_H * (y1 - y0)) * H)
    s = cv2.cvtColor(img, cv2.COLOR_RGB2BGR).copy()
    cv2.circle(s, (cx, cy), 12, (0, 255, 255), 2)
    cv2.putText(s, f"slot {slot} t={t:.1f}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.imwrite(str(d / f"play_{n:03d}.png"), s)
