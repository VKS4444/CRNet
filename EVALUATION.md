# How CRNet meets the brief (PS-AI-02)

Each requirement, where it lives in the code, and how to check it.

## Problem-statement alignment

| Requirement | How CRNet meets it | Evidence |
|---|---|---|
| Compact model, under 10M parameters | CRNet has **1,951,652** parameters (conv stem → 32×18 tile grid, 4 ResBlocks, 2-layer transformer, card CNN, FiLM placement head) | `crbot/model.py`; `tests/test_model.py::test_parameter_budget` |
| Trained from blank random weights | Seeded random init, no pre-trained backbone, no downloaded weights | `tests/test_model.py::test_random_init_is_seeded_and_from_scratch`; `evaluate.py --baseline` scores the untrained net as epoch 0 |
| No external AI APIs | Only torch, numpy, OpenCV, Flask, Pillow; no network calls | `requirements.txt` |
| Imitation learning / RL / self-play | Behaviour cloning on teacher + video + human demos, then PPO with GAE and a KL anchor to the BC policy | `train_bc.py`, `train_rl.py`; `tests/test_training_math.py` checks GAE and PPO against hand computations |
| Plays autonomously in BlueStacks | Screen in via ADB screenrecord (H.264), taps out via ADB; opens Training Camp and restarts matches itself | `play.py --auto-restart`, `crbot/storage.py::restart_match` |
| Live dashboard: placement heatmap | Live board + the model's placement heatmap for the card it is about to play, refreshed at 2 Hz | `dashboard.py` (`/api/live`) |
| Live dashboard: win rate from epoch 1 to final | `evaluate.py --baseline --every 5` scores epoch 0 (untrained), every 5th BC epoch and the RL checkpoints; the chart and an accessible table show each win rate with a 95% Wilson interval | `evaluate.py`, `runs/winrate.jsonl`, dashboard "Win rate by epoch" |
| Demo in Training Camp / Friendly Battle | One-click **Start game** on the dashboard; safety gate plays only vs "Trainer" opponents | `dashboard.py` `/api/start`, `crbot/vision.py::is_training_opponent` |

### Results so far

* **Teacher (Giant beatdown script):** 9 W – 4 L – 4 D over 17 Training Camp matches = 53% (95% CI 31–74%).
* **Data:** 36 teacher matches and 5 matches extracted from one gameplay video.
* **Imitation (BC):** validation tile top-5 goes from 12.7% at epoch 1 to 26.8% at epoch 3 (`bc_best.pt`). After that the
  model over-fits (train loss 0.54 vs validation 8.4 at epoch 30); more demonstration matches is the fix.
* **CRNet live win rate:** to measure, run
  `python evaluate.py --baseline --every 5 --matches 3` with Training Camp open; it fills the dashboard chart and table.

## Code quality

* `ruff` (pyflakes, pycodestyle, isort, bugbear, pyupgrade, bandit, simplify): **0 findings**. Config is in `pyproject.toml`.
* One module per concern under `crbot/` (adb, stream, vision, towers, cards, model, dataset, agent, teacher, video, storage,
  runlog, config); CLI scripts at the top level; developer tools in `tools/`.
* Config is validated on load; checkpoints have a single, safe entry point.

## Security

See [SECURITY.md](SECURITY.md): CSRF and DNS-rebinding guards, loopback-only binding, allow-listed inputs, no
`shell=True`, `weights_only` checkpoint loading, security headers, `pip-audit` and bandit rules in CI.

## Efficiency

`python tools/bench_latency.py` (writes `runs/latency.json`). On an RTX 4050 laptop:

| Stage | p50 | p95 |
|---|---|---|
| Vision (`Vision.observe`, one frame) | 1.1 ms | 2.2 ms |
| Decision (`Agent.decide`), CUDA | 11.7 ms | 48.9 ms |
| Decision (`Agent.decide`), CPU only | 35.4 ms | 74.9 ms |

The agent decides at 2 Hz (a 500 ms budget), so a full tick uses about 10–15% of it even on CPU.
Screen capture uses a persistent `adb screenrecord` H.264 stream decoded by ffmpeg instead of `screencap`
PNGs: **787 ms → 5.5 ms** per frame. The agent warms up CUDA before the first match so the first decision is not late.
Training uses mixed precision on the GPU; a BC epoch takes seconds.

## Testing

`pytest` runs **54 tests** offline, with no emulator, on synthetic screens and a throwaway data folder
(`tests/conftest.py`), at 63% line coverage of the core modules:

* `test_model.py`: parameter budget, shapes, seeded init, checkpoint round-trip, tampered pickle refused.
* `test_training_math.py`: GAE, elixir-leak penalty, masked log-probs, a PPO step, Wilson intervals.
* `test_perception.py`: elixir and battle detection, tile mapping, tower HP and glitch filtering, deploy tint, video signals.
* `test_data_and_teacher.py`: dataset globbing, result weighting, mirror augmentation, teacher decisions.
* `test_dashboard_security.py`: the API, every security control, accessibility markup, repo-wide invariants.

CI (`.github/workflows/ci.yml`) runs ruff, pytest with coverage, pip-audit and the CPU latency benchmark on each push.

## Accessibility (dashboard)

* `lang="en"`, a viewport meta tag, and labelled controls (`<label for>` on mode, match count and epoch slider).
* Live regions (`aria-live="polite"`) announce agent status, run log and selected epoch.
* Every chart canvas has `role="img"` and a description; win rates are also in a real `<table>` with headers and a caption.
* Visible `:focus-visible` outline; buttons are real `<button>` elements, usable from the keyboard.
* `prefers-reduced-motion` turns off transitions; the live frame has alt text.
* Text colours meet WCAG AA contrast on the dark background (muted text #8b90b0 on #181c2f is about 5.6:1).
