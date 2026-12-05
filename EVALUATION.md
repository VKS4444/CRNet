# Rubric → evidence

Each criterion of PS-AI-02 ([PROBLEM.md](PROBLEM.md)), the claim made for **CRNet**, the file that backs it,
and how to check it. Paths are relative to the repository root. Everything in the "Check" column runs
offline, without BlueStacks, except where it says "live".

## 1. Problem-statement alignment

| Claim | Evidence | Check |
|---|---|---|
| Compact: **1,951,652** parameters (< 10M) | `crbot/model.py` (`CRNet`); `tests/test_model.py::test_parameter_budget` | `pytest tests/test_model.py` |
| From blank random weights | `train_bc.py` `main()`: `torch.manual_seed(seed)` then `CRNet()`; nothing is downloaded. `tests/test_model.py::test_random_init_is_seeded_and_from_scratch` | read; `pytest tests/test_model.py` |
| The untrained network cannot play | Epoch-0 row in `runs/offline_eval.json`: 0% of plays within 2 tiles, 18-tile mean error | open the file |
| No pre-trained gameplay models, no external AI APIs | One loader (`crbot/model.py::read_ckpt`, `weights_only=True`, local `.pt` only); `tests/test_dashboard_security.py::test_checkpoints_are_only_loaded_safely`; `requirements.txt` has no AI SDKs | `git grep -n "torch.load\|requests\|openai\|anthropic"` |
| Imitation learning, then RL | `train_bc.py` (behaviour cloning, result-weighted, mirror augmentation, Gaussian tile targets); `train_rl.py` (PPO + GAE + KL anchor to BC); `tests/test_pipeline.py` trains from blank weights end to end | `pytest tests/test_pipeline.py tests/test_training_math.py` |
| Reads the board, manages elixir, chooses card and exact tile | `crbot/vision.py` (arena → 32×18 tile grid, card crops, elixir bar); action = WAIT or 4 cards × 576 tiles, masked by elixir (`Agent.action_mask`) | `pytest tests/test_perception.py` |
| **Beats a random and a naive bot** | Held-out matches, final checkpoint vs baselines: card slot 63.4% vs 25.4% random / 29.6% naive; tile top-5 26.8% vs 2.8% / 19.7%; mean tile error 4.09 vs 12.85 / 5.02 tiles. `runs/offline_eval.json`; chart `training_evidence/charts/03_final_vs_baselines.png` | `python evaluate_offline.py` |
| Progression from epoch 0/1 to the final checkpoint | `runs/metrics.jsonl` (30 BC epochs with held-out metrics and a heatmap each); `runs/offline_eval.json` (every epoch); charts `01_imitation_training.png`, `02_heldout_by_epoch.png`; dashboard panels | `python tools/build_evidence.py`; dashboard |
| Plays live and autonomously in BlueStacks | `play.py --auto-restart` / dashboard **Start**: opens Training Camp, plays, restarts; `crbot/storage.py::restart_match` (handles "Connection lost") | live |
| Live result vs the Trainer bot | The scripted teacher that produced the demonstrations: 9 W – 4 L – 5 D in 18 live Training Camp matches (`training_evidence/evidence.json`, from the result stored in each `data/matches/teacher2_*.npz`). CRNet per-checkpoint live win rate: `evaluate.py --baseline --every 5` → `runs/winrate.jsonl` | live |
| Live dashboard: placement heatmap + win rate from epoch 1 to final | `dashboard.py` + `web/`: live heatmap over the board, win rate by epoch (live, Wilson 95% CI) with a table, held-out progression vs baselines, per-epoch heatmap slider; `tests/test_dashboard_security.py` | `python dashboard.py` |
| Training Camp / Friendly Battle only | `crbot/vision.py::is_training_opponent` (opponent name must start with "Trainer"), otherwise the agent sits out; never presses Back | read |

## 2. Code quality

| Claim | Evidence |
|---|---|
| Lint-clean: ruff with pyflakes, pycodestyle, isort, bugbear, pyupgrade, bandit, simplify → 0 findings | `pyproject.toml`; CI step "Lint" |
| One module per concern | `crbot/` adb, stream, vision, towers, cards, model, infer, dataset, evaluation, agent, teacher, video, storage, runlog, config; CLIs at the top level; tools in `tools/`; web front end in `web/` (HTML, CSS, JS in separate files) |
| Single sources of truth | held-out split (`crbot/evaluation.py::heldout_split`, used by training and evaluation), checkpoint I/O (`read_ckpt`/`save_ckpt`), config validation (`Config.validate`) |
| Documented | module docstrings explain the why; README, PROBLEM, EVALUATION, SECURITY, training_evidence/EVIDENCE |

## 3. Security

See [SECURITY.md](SECURITY.md). In short: dashboard bound to loopback; Host allow-list (DNS rebinding); JSON-only, same-origin
POSTs (CSRF); allow-listed and clamped inputs; argv-list subprocesses, never `shell=True`; strict CSP with **no
`unsafe-inline`** (all script and style are external files, data written with `textContent`); `weights_only` checkpoint
loading; validated config; bandit rules and `pip-audit` in CI. Every control has a test in `tests/test_dashboard_security.py`.

## 4. Efficiency

| Claim | Evidence | Check |
|---|---|---|
| Full decision 1.8 ms p50 / 2.8 ms p95 on an RTX 4050 laptop (500 ms budget) | `runs/latency.json` | `python tools/bench_latency.py` |
| CUDA Graph replay: forward 15.4 → 1.4 ms | `crbot/infer.py`; `tests/test_evaluation_and_infer.py::test_cuda_graph_matches_eager_for_new_inputs` | same |
| Screen capture 787 → 5.5 ms per frame | persistent `adb screenrecord` H.264 stream decoded by ffmpeg (`crbot/stream.py`) instead of PNG `screencap` | live |
| Small model, fast training | 1.95M params; 30 BC epochs take a few minutes on the laptop GPU (mixed precision) | `python train_bc.py` |
| Dashboard does no needless work | results files re-read only when their mtime changes (`dashboard.py::_cached`) | read |

## 5. Testing

66 pytest tests, all offline, on synthetic screens and a throwaway data folder (`tests/conftest.py`), 70% line coverage:

| File | What it pins down |
|---|---|
| `test_model.py` | parameter budget, output shapes, seeded init, checkpoint round-trip, tampered pickle refused |
| `test_training_math.py` | GAE vs hand computation, elixir-leak penalty, masked log-probs, a PPO step, Wilson intervals |
| `test_evaluation_and_infer.py` | scoring maths vs hand computation, random baseline at chance, deterministic disjoint split, Gaussian tile targets, CUDA Graph == eager |
| `test_pipeline.py` | blank weights → imitation training → offline evaluation through the real CLIs |
| `test_perception.py` | elixir, battle detection, tile mapping, tower HP + glitch filter, deploy tint, video signals |
| `test_data_and_teacher.py` | dataset globs, result weighting, mirror augmentation, teacher decisions |
| `test_dashboard_security.py` | API, every security control, CSP, accessibility markup, repo-wide invariants |

CI (`.github/workflows/ci.yml`) runs lint, tests with coverage, `pip-audit` and the CPU benchmark on every push.

## 6. Accessibility (dashboard)

* `lang="en"`, viewport meta, responsive single-column layout under 900 px, skip link to the results.
* Every control has a `<label for>`; buttons are real `<button>`s, fully keyboard operable; visible `:focus-visible` ring.
* `aria-live="polite"` on agent status, run log and selected epoch.
* Every chart canvas has `role="img"` and a description, and its numbers are also in a real `<table>` with a caption and `scope` headers.
* `prefers-reduced-motion` honoured; live frame has alt text; muted text #a3a8c7 on #181c2f ≈ 7:1 contrast (WCAG AA/AAA).
