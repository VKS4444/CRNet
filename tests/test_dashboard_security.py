"""Dashboard API: CSRF / DNS-rebinding guards, input validation, security headers, accessibility
markup, and repo-wide security invariants (no unsafe deserialisation, no shell=True)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

import dashboard
from crbot.config import Config, load_config

REPO = Path(__file__).resolve().parent.parent
LOCAL = {"base_url": "http://127.0.0.1:8050"}
JSON = {"Content-Type": "application/json"}


class FakeProc:
    pid = 4242

    def __init__(self, cmd, **kw):
        self.cmd, self.ret = cmd, None

    def poll(self):
        return self.ret

    def terminate(self):
        self.ret = 0

    def wait(self, timeout=None):
        self.ret = 0


@pytest.fixture
def client(monkeypatch):
    started = []
    monkeypatch.setattr(dashboard.subprocess, "Popen", lambda cmd, **kw: started.append(cmd) or FakeProc(cmd))
    monkeypatch.setattr(dashboard.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(dashboard, "_proc", None)
    c = dashboard.app.test_client()
    c.started = started
    return c


def test_index_and_apis_load(client):
    for path in ("/", "/static/app.js", "/static/style.css", "/api/live", "/api/metrics", "/api/run"):
        assert client.get(path, **LOCAL).status_code == 200


def test_start_teacher_then_stop(client):
    r = client.post("/api/start", data=json.dumps({"mode": "teacher", "matches": 3}), headers=JSON, **LOCAL)
    assert r.status_code == 200 and r.get_json()["ok"]
    cmd = client.started[-1]
    assert "--auto-restart" in cmd and cmd[cmd.index("--matches") + 1] == "3"
    assert "teach.py" in cmd
    again = client.post("/api/start", data=json.dumps({"mode": "teacher"}), headers=JSON, **LOCAL)
    assert again.status_code == 409                                    # one run at a time
    assert client.post("/api/stop", data="{}", headers=JSON, **LOCAL).get_json()["was_running"]


def test_matches_are_clamped(client):
    client.post("/api/start", data=json.dumps({"mode": "teacher", "matches": 10_000}), headers=JSON, **LOCAL)
    cmd = client.started[-1]
    assert cmd[cmd.index("--matches") + 1] == "100"


@pytest.mark.parametrize("body,code", [
    ({"mode": "rm -rf"}, 400), ({"mode": "teacher", "matches": "lots"}, 400), ([1, 2], 400),
])
def test_start_rejects_bad_input(client, body, code):
    r = client.post("/api/start", data=json.dumps(body), headers=JSON, **LOCAL)
    assert r.status_code == code and not client.started


def test_crnet_mode_needs_a_checkpoint(client):
    r = client.post("/api/start", data=json.dumps({"mode": "crnet"}), headers=JSON, **LOCAL)
    assert r.status_code == 400 and "checkpoint" in r.get_json()["error"]


def test_cross_site_form_post_is_refused(client):
    # what an attacker page can send without a CORS preflight: a form/text POST
    r = client.post("/api/start", data="mode=teacher", content_type="application/x-www-form-urlencoded", **LOCAL)
    assert r.status_code == 415 and not client.started


def test_foreign_origin_is_refused(client):
    r = client.post("/api/start", data=json.dumps({"mode": "teacher"}), headers={**JSON, "Origin": "https://evil.example"},
                    **LOCAL)
    assert r.status_code == 403 and not client.started


def test_dns_rebinding_host_is_refused(client):
    r = client.get("/api/run", base_url="http://evil.example:8050")
    assert r.status_code == 403


def test_security_headers(client):
    h = client.get("/", **LOCAL).headers
    assert h["X-Frame-Options"] == "DENY"
    assert h["X-Content-Type-Options"] == "nosniff"
    csp = h["Content-Security-Policy"]
    assert "frame-ancestors 'none'" in csp and "script-src 'self';" in csp
    assert "unsafe-inline" not in csp and "unsafe-eval" not in csp      # no inline script or style at all


def test_page_has_no_inline_script_or_html_injection(client):
    html = client.get("/", **LOCAL).get_data(as_text=True)
    assert not re.search(r"<script(?![^>]*\bsrc=)", html)             # every <script> is an external file
    assert not re.search(r"\son\w+=", html) and "style=" not in html   # no inline handlers / styles (CSP)
    js = client.get("/static/app.js", **LOCAL).get_data(as_text=True)
    assert "innerHTML" not in js and "eval(" not in js                  # data is written with textContent


def test_metrics_include_offline_eval_and_teacher(client, root):
    (root / "runs").mkdir(exist_ok=True)
    (root / "runs" / "offline_eval.json").write_text(json.dumps({"rows": [{"name": "random", "play_acc": 0.25}]}))
    d = client.get("/api/metrics", **LOCAL).get_json()
    assert d["offline"]["rows"][0]["name"] == "random" and "teacher" in d


def test_dashboard_is_accessible(client):
    html = client.get("/", **LOCAL).get_data(as_text=True)
    css = client.get("/static/style.css", **LOCAL).get_data(as_text=True)
    assert '<html lang="en"' in html
    assert 'aria-live="polite"' in html                             # status changes are announced
    assert re.search(r'<label[^>]+for="mode"', html) and re.search(r'<label[^>]+for="nMatch"', html)
    for cid in ("wr", "curves", "rl", "heat", "epHeat"):           # every chart has a text alternative
        assert re.search(rf'id="{cid}"[^>]*(role="img"[^>]*aria-label|aria-label[^>]*role="img")', html), cid
    assert 'id="wrTable"' in html                                  # win-rate numbers as a real table
    assert ":focus-visible" in css and "prefers-reduced-motion" in css
    assert 'href="#main"' in html and 'id="main"' in html          # skip link for keyboard users
    assert 'alt="' in html and 'id="offTable"' in html


def test_server_binds_to_loopback_only():
    src = (REPO / "dashboard.py").read_text(encoding="utf-8")
    assert 'app.run("127.0.0.1"' in src and "0.0.0.0" not in src


# ------------------------------------------------------------------ config validation
@pytest.mark.parametrize("field,value", [
    ("arena", [0, 0, 2, 1]), ("card_slots", [[0.5, 0.5]]), ("decision_hz", 0), ("device", "127.0.0.1:5555 & calc"),
])
def test_config_rejects_bad_values(field, value):
    cfg = Config()
    setattr(cfg, field, value)
    with pytest.raises(ValueError):
        cfg.validate()


def test_config_file_must_be_an_object(tmp_path):
    p = tmp_path / "config.json"
    p.write_text("[1, 2]")
    with pytest.raises(ValueError):
        load_config(p)


# ------------------------------------------------------------------ repo-wide invariants
def py_sources():
    return [p for p in REPO.rglob("*.py") if not ({"tests", ".venv", "data", "runs"} & set(p.parts))]


def test_checkpoints_are_only_loaded_safely():
    hits = [(p.name, line) for p in py_sources() for line in p.read_text(encoding="utf-8").splitlines()
            if "torch.load(" in line]
    assert hits and all(name == "model.py" and "weights_only=True" in line for name, line in hits), hits


def test_no_shell_true_and_no_eval():
    for p in py_sources():
        src = p.read_text(encoding="utf-8")
        assert "shell=True" not in src, p
        assert not re.search(r"(?<![\w.])eval\(", src), p
