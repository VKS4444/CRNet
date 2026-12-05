"""Live judging dashboard:  python dashboard.py  ->  http://127.0.0.1:8050

* live arena with the model's placement heatmap overlaid, elixir, card probabilities
* win-rate progression from epoch 0/1 to the final checkpoint (live Training Camp, Wilson 95% CI)
* held-out evaluation vs random / naive baselines, training curves, per-epoch heatmap scrubber
* Start / Stop of autonomous play

The page itself lives in web/ (index.html, style.css, app.js) so the CSP can forbid inline script.
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path

from flask import Flask, jsonify, request, send_file, send_from_directory

from crbot.agent import LIVE_FRAME
from crbot.config import ROOT
from crbot.runlog import CKPT_DIR, LIVE, METRICS, RUNS, WINRATE, read

WEB = Path(__file__).resolve().parent / "web"
app = Flask(__name__, static_folder=str(WEB), static_url_path="/static")
LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]"}


# ------------------------------------------------------------------------------- security
@app.before_request
def _guard():
    """The dashboard can start a process that drives the emulator, so only this machine's own
    browser tab may use it:
    * Host must be loopback  -> blocks DNS-rebinding (evil.com resolving to 127.0.0.1)
    * POSTs must be JSON and same-origin -> a cross-site page can't trigger Start (CSRF): a JSON
      POST needs a CORS preflight, which this server never approves."""
    host = (request.host or "").rsplit(":", 1)[0]
    if host not in LOCAL_HOSTS:
        return jsonify({"ok": False, "error": "forbidden host"}), 403
    if request.method == "POST":
        if not request.is_json:
            return jsonify({"ok": False, "error": "JSON body required"}), 415
        origin = request.headers.get("Origin")
        if origin and origin.split("://", 1)[-1].rsplit(":", 1)[0] not in LOCAL_HOSTS:
            return jsonify({"ok": False, "error": "cross-origin request refused"}), 403
    return None


@app.after_request
def _headers(resp):
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"                     # no clickjacking of the Start button
    resp.headers["Referrer-Policy"] = "no-referrer"
    resp.headers["Content-Security-Policy"] = ("default-src 'self'; img-src 'self'; style-src 'self'; script-src 'self'; "
                                               "connect-src 'self'; object-src 'none'; base-uri 'none'; "
                                               "form-action 'none'; frame-ancestors 'none'")
    return resp


# ------------------------------------------------------------- start / stop autonomous play
GAME_LOG = RUNS / "game.log"
_proc: subprocess.Popen | None = None
_mode = None
_lock = threading.Lock()


def _checkpoint():
    for name in ("rl_latest.pt", "bc_best.pt"):
        if (CKPT_DIR / name).exists():
            return CKPT_DIR / name
    return None


def _running() -> bool:
    return _proc is not None and _proc.poll() is None


@app.post("/api/start")
def start():
    """Launch autonomous play: the script opens Training Camp itself, then plays and restarts."""
    global _proc, _mode
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({"ok": False, "error": "expected a JSON object"}), 400
    mode = body.get("mode", "crnet")
    try:
        matches = max(1, min(int(body.get("matches", 5)), 100))
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "matches must be a number 1-100"}), 400
    with _lock:
        if _running():
            return jsonify({"ok": False, "error": f"already running ({_mode})"}), 409
        if mode == "crnet":
            ck = _checkpoint()
            if ck is None:
                return jsonify({"ok": False, "error": "no trained checkpoint yet - train first or pick Teacher"}), 400
            cmd = [sys.executable, "-u", "play.py", "--ckpt", str(ck), "--matches", str(matches), "--auto-restart"]
        elif mode == "teacher":
            cmd = [sys.executable, "-u", "teach.py", "--matches", str(matches), "--auto-restart"]
        else:
            return jsonify({"ok": False, "error": "mode must be crnet or teacher"}), 400
        RUNS.mkdir(parents=True, exist_ok=True)
        with open(GAME_LOG, "w", encoding="utf-8") as log:     # the child keeps its own handle
            _proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        _mode = mode
    return jsonify({"ok": True, "mode": mode, "matches": matches, "cmd": " ".join(cmd[2:])})


@app.post("/api/stop")
def stop():
    with _lock:
        if not _running():
            return jsonify({"ok": True, "was_running": False})
        # kill the whole tree: the player also owns adb screenrecord + ffmpeg children
        if sys.platform == "win32":    # kill the whole tree: the player owns adb screenrecord + ffmpeg children
            subprocess.run(["taskkill", "/PID", str(_proc.pid), "/T", "/F"], capture_output=True)
        else:
            _proc.terminate()
        _proc.wait(timeout=10)
    return jsonify({"ok": True, "was_running": True})


@app.get("/api/run")
def run_status():
    tail = []
    if GAME_LOG.exists():
        lines = [ln for ln in GAME_LOG.read_text(encoding="utf-8", errors="replace").splitlines()
                 if ln.strip() and "warn" not in ln.lower()]
        tail = lines[-6:]
    ck = _checkpoint()
    return jsonify({"running": _running(), "mode": _mode, "exit": None if _proc is None else _proc.poll(),
                    "checkpoint": ck.name if ck else None, "log": tail})


@app.get("/api/live")
def live():
    try:
        return jsonify(json.loads(LIVE.read_text()))
    except Exception:
        return jsonify({})


OFFLINE = RUNS / "offline_eval.json"
EVIDENCE = ROOT / "training_evidence" / "evidence.json"
_cache: dict = {}


def _cached(path: Path, load):
    """Re-read a results file only when it changed (the page polls every 5 s; metrics.jsonl holds
    a heatmap per epoch)."""
    try:
        stamp = path.stat().st_mtime_ns
    except OSError:
        return None
    hit = _cache.get(path)
    if hit is None or hit[0] != stamp:
        hit = _cache[path] = (stamp, load(path))
    return hit[1]


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/metrics")
def metrics():
    evidence = _cached(EVIDENCE, _json) or {}
    return jsonify({"metrics": _cached(METRICS, read) or [], "winrate": _cached(WINRATE, read) or [],
                    "offline": _cached(OFFLINE, _json),
                    "teacher": evidence.get("live_training_camp", {}).get("teacher_v2")})


@app.get("/frame.jpg")
def frame():
    if not LIVE_FRAME.exists():
        return ("", 404)
    r = send_file(LIVE_FRAME, mimetype="image/jpeg", max_age=0)
    r.headers["Cache-Control"] = "no-store"
    return r


@app.get("/")
def index():
    return send_from_directory(WEB, "index.html")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8050)
    app.run("127.0.0.1", ap.parse_args().port, debug=False, threaded=True)
