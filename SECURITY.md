# Security

CRNet runs locally: a Python process that talks to BlueStacks over ADB, and a Flask dashboard. It has no
accounts, collects no credentials and makes no network calls beyond the local ADB port and `127.0.0.1`.

## Threat model and controls

| Threat | Control | Where | Test |
|---|---|---|---|
| A web page in your browser POSTs to the dashboard and starts or stops the bot (CSRF) | POST must be `application/json`, which a cross-site form can't send without a CORS preflight; the server sends no CORS headers. A foreign `Origin` is refused with 403 | `dashboard.py` `_guard` | `test_cross_site_form_post_is_refused`, `test_foreign_origin_is_refused` |
| DNS rebinding: an attacker's hostname resolves to 127.0.0.1 | `Host` must be `127.0.0.1`, `localhost` or `[::1]`, otherwise 403 | `_guard` | `test_dns_rebinding_host_is_refused` |
| Dashboard reachable from the LAN | Binds to `127.0.0.1` only | `dashboard.py` `__main__` | `test_server_binds_to_loopback_only` |
| Command injection through the Start API | `mode` is an allow-list (`crnet`, `teacher`); `matches` is cast to int and clamped to 1–100; the command is an argv list, never `shell=True` | `/api/start` | `test_start_rejects_bad_input`, `test_matches_are_clamped`, `test_no_shell_true_and_no_eval` |
| Command injection through `config.json` | `Config.validate()` rejects shell metacharacters in `device`, out-of-range boxes and malformed slots | `crbot/config.py` | `test_config_rejects_bad_values`, `test_config_file_must_be_an_object` |
| A tampered `.pt` checkpoint runs code when loaded (pickle) | Every checkpoint goes through one function, `read_ckpt`, which uses `torch.load(weights_only=True)`, accepts only existing `.pt` files and stores only plain metrics | `crbot/model.py` | `test_tampered_checkpoint_is_refused`, `test_checkpoints_are_only_loaded_safely` |
| Clickjacking / content sniffing / XSS in the dashboard | Strict CSP: `script-src 'self'; style-src 'self'` with **no `unsafe-inline`** (all HTML, CSS and JS are separate files in `web/`, no inline handlers or styles), plus `object-src 'none'`, `base-uri 'none'`, `form-action 'none'`, `frame-ancestors 'none'`; `X-Frame-Options: DENY`, `nosniff`, `Referrer-Policy: no-referrer`; the page writes data with `textContent`, never `innerHTML` | `_headers`, `web/app.js` | `test_security_headers`, `test_page_has_no_inline_script_or_html_injection` |
| Two runs fighting over the emulator | One run at a time (409); Stop kills the whole process tree | `/api/start`, `/api/stop` | `test_start_teacher_then_stop` |
| Known-vulnerable dependencies | Version ranges in `requirements.txt`; `pip-audit` runs in CI | `.github/workflows/ci.yml` | CI |
| Insecure code patterns | `ruff` with the bandit (`S`) rule set runs in CI | `pyproject.toml` | CI |

## Known dependency advisories

`pip-audit` (December 2026) reports advisories only against **torch < 2.10**. We stay on torch 2.6 (CUDA 12.4
wheel) because it is the build tested end to end on the demo laptop. These advisories concern loading untrusted model
files and distributed/JIT features CRNet doesn't use; checkpoint loading is already restricted to `weights_only=True`
on local `.pt` files we trained ourselves. Moving to torch ≥ 2.10 is the planned fix once it is re-tested on the GPU.
CI reports the audit without failing the build for this reason.

## Safe-play rules (game side)

* The agent only acts when the opponent's name starts with **"Trainer"** (Training Camp bots). In any other
  match it sits out. It never plays ranked matches against real people.
* It never taps blind and never presses Back; restarts use template-matched buttons only.
* It never types credentials. If Supercell shows "Connection lost" it presses Retry and waits.
* Supercell's terms forbid automated play in ladder matches: use Training Camp or Friendly Battles on a test account.

## Reporting

Open a private security advisory on the GitHub repository, or message the maintainers directly.
