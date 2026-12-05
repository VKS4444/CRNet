"""Low-latency screen stream: `adb screenrecord` H.264 -> BlueStacks' ffmpeg -> RGB frames.

A raw `screencap` of 900x1600 costs ~700 ms over ADB; this stream delivers a
fresh 450x800 frame every ~30 ms. Android 9 stops screenrecord after 180 s, so a
new pipeline is started every 170 s while the old one is still running: there is
no gap in frames mid-match.
"""
from __future__ import annotations

import subprocess
import threading
import time
from pathlib import Path

import numpy as np

FFMPEG = Path(r"C:\Program Files\BlueStacks_nxt\ffmpeg.exe")
ROTATE_S = 170


class ScreenStream:
    def __init__(self, adb_path: str, device: str, width: int = 450, height: int = 800, bitrate: str = "6M"):
        self.cmd_rec = [adb_path, "-s", device, "exec-out", "screenrecord", "--output-format=h264",
                        f"--size={width}x{height}", f"--bit-rate={bitrate}", "-"]
        self.cmd_dec = [str(FFMPEG), "-hide_banner", "-loglevel", "error", "-probesize", "200000",
                        "-analyzeduration", "100000", "-f", "h264", "-i", "pipe:0",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
        self.w, self.h = width, height
        self.frame: np.ndarray | None = None
        self.t_frame = 0.0
        self._stop = False
        self._cv = threading.Condition()
        self._procs: list = []
        threading.Thread(target=self._supervisor, daemon=True).start()

    def _supervisor(self):
        while not self._stop:
            done = threading.Event()
            threading.Thread(target=self._pipeline, args=(done,), daemon=True).start()
            done.wait(ROTATE_S)              # rotate early, or immediately if the pipeline died

    def _pipeline(self, done: threading.Event):
        n = self.w * self.h * 3
        rec = subprocess.Popen(self.cmd_rec, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        dec = subprocess.Popen(self.cmd_dec, stdin=rec.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        rec.stdout.close()
        self._procs += [rec, dec]
        try:
            while not self._stop:
                buf = dec.stdout.read(n)
                if len(buf) < n:
                    break
                with self._cv:
                    self.frame = np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3)
                    self.t_frame = time.time()
                    self._cv.notify_all()
        finally:
            for p in (dec, rec):
                try:
                    p.kill()
                except Exception:
                    pass
            done.set()

    def latest(self, timeout: float = 10.0) -> np.ndarray:
        with self._cv:
            if self.frame is None:
                self._cv.wait_for(lambda: self.frame is not None, timeout)
            if self.frame is None:
                raise RuntimeError("no frames from the screenrecord stream")
            return self.frame

    def close(self):
        self._stop = True
        for p in self._procs:
            try:
                p.kill()
            except Exception:
                pass
