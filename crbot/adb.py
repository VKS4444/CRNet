"""Thin, low-latency ADB bridge to a BlueStacks instance.

* screenshots: `exec-out screencap` raw RGBA (no PNG encode -> ~2-3x faster)
* input: one persistent `adb shell` whose stdin we write `input tap/swipe` into,
  so each action costs a pipe write instead of a new process.
"""
from __future__ import annotations

import contextlib
import struct
import subprocess
import threading

import numpy as np

from .config import Config


class ADB:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.base = [cfg.adb_path, "-s", cfg.device]
        subprocess.run([cfg.adb_path, "connect", cfg.device], capture_output=True, timeout=15)
        self.width, self.height = self._screen_size()
        self._shell = subprocess.Popen(self.base + ["shell"], stdin=subprocess.PIPE,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self._lock = threading.Lock()
        self.stream = None
        if cfg.use_stream:
            from .stream import ScreenStream
            self.stream = ScreenStream(cfg.adb_path, cfg.device)

    # ------------------------------------------------------------------ info
    def _screen_size(self) -> tuple[int, int]:
        out = subprocess.run(self.base + ["shell", "wm", "size"], capture_output=True, text=True, timeout=10).stdout
        # "Physical size: 720x1280" (+ maybe "Override size: ...") -> use the last one
        sizes = [line.split(":")[-1].strip() for line in out.splitlines() if "size" in line]
        if not sizes:
            raise RuntimeError(f"Could not reach {self.cfg.device}. Is BlueStacks running with ADB enabled?\n{out}")
        w, h = map(int, sizes[-1].split("x"))
        return w, h

    # ------------------------------------------------------------ screenshot
    def screenshot(self) -> np.ndarray:
        """Return the current screen as an RGB uint8 array (H, W, 3), portrait.

        Uses the H.264 stream (450x800, ~30 ms old) when enabled; all regions are
        normalised so the lower resolution needs no recalibration.
        """
        if self.stream is not None:
            return self.stream.latest()
        return self.screenshot_full()

    def screenshot_full(self) -> np.ndarray:
        """Full-resolution screencap over ADB (~700 ms). Used for calibration/templates."""
        raw = subprocess.run(self.base + ["exec-out", "screencap"], capture_output=True, timeout=10).stdout
        w, h, _fmt = struct.unpack_from("<III", raw, 0)
        n = w * h * 4
        header = len(raw) - n                     # 12 bytes on old Android, 16 on newer
        img = np.frombuffer(raw, np.uint8, n, header).reshape(h, w, 4)[..., :3]
        if w > h:                                  # emulator reported landscape: rotate to portrait
            img = np.rot90(img, k=-1)
        return np.ascontiguousarray(img)

    # ----------------------------------------------------------------- input
    def _send(self, cmd: str) -> None:
        with self._lock:
            self._shell.stdin.write((cmd + "\n").encode())
            self._shell.stdin.flush()

    def tap(self, nx: float, ny: float) -> None:
        self._send(f"input tap {int(nx * self.width)} {int(ny * self.height)}")

    def drag(self, nx0: float, ny0: float, nx1: float, ny1: float, ms: int = 120) -> None:
        self._send(f"input swipe {int(nx0 * self.width)} {int(ny0 * self.height)} "
                   f"{int(nx1 * self.width)} {int(ny1 * self.height)} {ms}")

    def play_card(self, slot_xy: tuple[float, float], target_xy: tuple[float, float]) -> None:
        """Drag the hand card onto the target tile: one atomic gesture, so there is no
        selection state to get out of sync (tap-to-select can toggle a card off)."""
        self.drag(*slot_xy, *target_xy, ms=180)

    def close(self) -> None:
        if self.stream is not None:
            self.stream.close()
        with contextlib.suppress(OSError):           # shell may already be gone
            self._shell.stdin.close()
            self._shell.terminate()
