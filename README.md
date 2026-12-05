# CRNet: a Clash Royale agent trained from blank weights

**PS-AI-02: build and train a deep-learning model from scratch to play Clash Royale.** CRNet is a
1,951,652-parameter CNN + Transformer policy (under the 10M cap). It starts from blank random weights,
learns by imitation and then reinforcement learning, and plays Clash Royale autonomously in BlueStacks:
screen pixels in, ADB taps out, about 2 ms per decision on a laptop GPU. A live dashboard shows the
placement heatmap and the win-rate progression from epoch 0/1 to the final checkpoint.

[![ci](https://github.com/VKS4444/CRNet/actions/workflows/ci.yml/badge.svg)](https://github.com/VKS4444/CRNet/actions/workflows/ci.yml)
![params](https://img.shields.io/badge/parameters-1.95M_(%3C10M)-blue)
![tests](https://img.shields.io/badge/tests-66_passing-brightgreen)
![coverage](https://img.shields.io/badge/coverage-70%25-green)
![lint](https://img.shields.io/badge/ruff_%2B_bandit-0_findings-brightgreen)
![latency](https://img.shields.io/badge/decision-1.8_ms_GPU-brightgreen)

| | |
|---|---|
| Problem statement | [PROBLEM.md](PROBLEM.md) |
| Rubric → evidence map | [EVALUATION.md](EVALUATION.md) (claim → file → how to check) |
| Training evidence | [training_evidence/](training_evidence/EVIDENCE.md): charts, `evidence.json`, checkpoint hash |
| Submission checkpoint | [`runs/ckpt/bc_best.pt`](runs/ckpt/bc_best.pt) (7.9 MB) |
| Security | [SECURITY.md](SECURITY.md) |
| Live demo | `start.bat` → http://127.0.0.1:8050 → **▶ Start game** (Training Camp only) |

```
BlueStacks ──adb screenrecord (H.264)──► vision.py ──► CRNet ──► card + tile ──adb drag──► BlueStacks
                                            │                         │
                                            └── runs/live.json ◄──────┘──► dashboard.py (heatmap, win rate, Start/Stop)
```

## Problem statement (PS-AI-02): how CRNet meets it

| Requirement | How CRNet meets it | Where |
|---|---|---|
| Compact model, < 10M parameters | **1,951,652** parameters (19.5% of the budget), asserted by a test | [`crbot/model.py`](crbot/model.py), `tests/test_model.py` |
| From blank random weights, no pre-trained gameplay models | `torch.manual_seed(0)` → `CRNet()`; no downloaded weights; every load goes through one `weights_only=True` loader of this repo's own `.pt` files | [`train_bc.py`](train_bc.py), [`crbot/model.py`](crbot/model.py) |
| No external AI APIs | Decisions run locally in PyTorch; the only I/O is ADB to the emulator and the loopback dashboard | [`crbot/agent.py`](crbot/agent.py), [`requirements.txt`](requirements.txt) |
| Imitation learning / RL / self-play | Behaviour cloning on 41 demonstrated matches (scripted teacher + a gameplay video), then PPO with GAE and a KL anchor to the imitation policy | [`train_bc.py`](train_bc.py), [`train_rl.py`](train_rl.py) |
| Reads the board, manages elixir, picks cards and exact tiles | Pixels → 32×18 tile grid; elixir read from the bar and used as an input and an action mask; one action = WAIT or one of 4 cards × 576 tiles | [`crbot/vision.py`](crbot/vision.py), [`crbot/model.py`](crbot/model.py) |
| Plays live and autonomously, in real time | Opens Training Camp, plays and restarts by itself at 2 Hz; vision + decision ≈ 9 ms p95 on GPU of a 500 ms tick | [`play.py`](play.py), [`crbot/storage.py`](crbot/storage.py) |
| Beats a random or naive bot | On held-out matches the final model beats a **random** policy and a **naive** most-common-move bot on every placement measure (table below). The scripted teacher it learned from wins 50% of live Training Camp matches vs the Trainer bot | [`runs/offline_eval.json`](runs/offline_eval.json), [`training_evidence/`](training_evidence/EVIDENCE.md) |
| Live dashboard: placement heatmap + win rate from epoch 1 to final | Live board with the heatmap overlaid; win rate by epoch with 95% Wilson intervals (live), held-out progression from epoch 0, per-epoch heatmap scrubber | [`dashboard.py`](dashboard.py), [`web/`](web/) |
| Demo in Training Camp / Friendly Battle | One-click Start; acts only when the opponent's name starts with "Trainer" and never presses Back | [`crbot/vision.py`](crbot/vision.py) `is_training_opponent` |

## Results

**Held-out matches** (3 matches / 964 decision ticks / 71 card plays that training never saw; every tick scored).
Reproduce with `python evaluate_offline.py`.

| Policy | Right card slot | Tile in top-5 | Within 2 tiles | Mean tile error |
|---|---|---|---|---|
| Random (uniform card and tile) | 25.4% | 2.8% | 2.8% | 12.85 tiles |
| Naive bot (most common move, most common tile) | 29.6% | 19.7% | 23.9% | 5.02 tiles |
| CRNet, epoch 0 (blank weights) | 33.8% | 0.0% | 0.0% | 17.99 tiles |
| **CRNet final (`bc_best.pt`, epoch 5)** | **63.4%** | **26.8%** | **25.4%** | **4.09 tiles** |

![held-out progression](training_evidence/charts/02_heldout_by_epoch.png)

**Live Training Camp** (BlueStacks, vs the Trainer bot): the scripted Giant-beatdown teacher that produced the
demonstrations went **9 W – 4 L – 5 D** over 18 matches (50%, 95% CI 29–71%).
CRNet's own live win rate per checkpoint comes from `python evaluate.py --baseline --every 5 --matches 3`. It
writes `runs/winrate.jsonl` and fills the dashboard's win-rate chart and table.

Honest limits: 41 demonstration matches is little data. After about epoch 5 the model starts to over-fit
(see [chart 01](training_evidence/charts/01_imitation_training.png)), and `bc_best.pt` is picked on the validation loss of the same held-out
matches. More demonstrations, then PPO in live matches, is the path to a higher win rate.

## Efficiency

| Stage (RTX 4050 laptop, `python tools/bench_latency.py`) | p50 | p95 |
|---|---|---|
| Screen capture (persistent H.264 stream, was 787 ms with `screencap`) | 5.5 ms | — |
| Vision: arena + cards + elixir from one frame | 3.2 ms | 6.4 ms |
| CRNet forward, eager PyTorch | 15.4 ms | 22.4 ms |
| **CRNet forward, CUDA Graph replay** ([`crbot/infer.py`](crbot/infer.py)) | **1.4 ms** | **3.0 ms** |
| **Full decision** (`Agent.decide`: forward + mask + pick + heatmap) | **1.8 ms** | **2.8 ms** |

The model is small enough that a GPU forward pass is dominated by kernel launches, so live play records it once as
a CUDA Graph and replays it (8–10× faster; a test checks the outputs match eager). Post-processing runs on CPU
after a single device-to-host copy. On CPU only, a decision takes about 35–100 ms depending on machine load, still
well inside the 500 ms tick.

## Quick start (teammates)
1. Install [BlueStacks 5](https://www.bluestacks.com/) and Clash Royale. In BlueStacks: **Settings → Advanced → Android Debug Bridge: on**, and **Settings → Display → Portrait, 900×1600**.
2. Install [Python 3.11+](https://www.python.org/downloads/) (tick "Add to PATH").
3. Double-click **`start.bat`**. The first run installs PyTorch and the other dependencies (a few minutes), then opens the dashboard at http://127.0.0.1:8050.
4. Open Clash Royale on the main screen, pick **CRNet (trained model)** or **Scripted teacher**, set the number of matches and press **▶ Start game**. The agent opens Training Camp by itself, plays, and starts the next match. **■ Stop** ends it at once.

The trained model ships as `runs/ckpt/bc_best.pt`. Safety: the agent only plays when the opponent's name starts with "Trainer" (Training Camp bots); it sits out any other match and never presses Back.

If your BlueStacks ADB port isn't `127.0.0.1:5555`, change `device` in `config.json` (created on first run).

## Model (`crbot/model.py`)
| Part | What it does |
|---|---|
| Arena encoder | 3 stacked frames (9×128×72) pass through a conv stem down to exactly the **32×18 tile grid**. Then 4 ResBlocks and a 2-layer transformer, so every tile can see the whole board. |
| Card encoder | A small CNN reads each of the 4 hand cards from pixels. A greyed-out card means it is unaffordable, and the network learns that cue. |
| Elixir | The count is read from the bar's colour and fed in as a soft one-hot. |
| Card head | Gives 5 logits: play slot 1–4, or **WAIT**. Waiting for the right elixir count is a learnt action. |
| Placement head | Card embedding → FiLM on the board features → **18×32 heatmap for each card**. |
| Value head | Gives the baseline used by PPO. |

## Training pipeline
0. **Demonstrations.** Three sources, all saved as shards in `data/matches/`:
   * `teach.py --matches 20 --auto-restart`: a scripted Giant-beatdown player (`crbot/teacher.py`) plays Training Camp. It wins about 53% (9-4-4 over 17).
   * `learn_video.py "<video>.mp4" --debug`: recovers plays from gameplay videos. The played card is the slot that turns empty, and the placement is the card-name label the game prints at the drop point.
   * `record.py`: your own matches, captured from touch events.
1. **Imitation learning** (`train_bc.py`). The agent clones the demonstrated card and tile choices from blank weights. Winning matches count 3×, and mirroring left↔right doubles the data. Tile targets are a Gaussian around the demonstrated tile (`--tile-sigma 1`), so a drop one tile off still earns most of the credit. 15% of the `teacher2_*` + `video_*` matches are held out; the weaker v1 teacher matches (`--extra-train`) are used for training only.
2. **Reinforcement learning** (`train_rl.py`). PPO runs in live Training Camp matches, starting from the BC checkpoint. The reward is ±1 for a win or loss, with a small penalty for leaking elixir. A KL anchor keeps the agent close to the BC policy.
3. **Offline evaluation** (`evaluate_offline.py`). The untrained net, every epoch, a random policy and a naive bot are all scored on the held-out matches → `runs/offline_eval.json`. `tools/build_evidence.py` redraws `training_evidence/`.
4. **Live evaluation** (`evaluate.py --baseline --every 5`). The untrained net (epoch 0) and each checkpoint play N matches; win rate and its 95% Wilson interval go to `runs/winrate.jsonl` and the dashboard.

## Setup (once)
1. In BlueStacks, go to **Settings → Advanced** and turn on **Android Debug Bridge**. Note the port (usually `127.0.0.1:5555`) and set it as `device` in `config.json`. Then go to **Settings → Display**, choose **Portrait**, and set the resolution to 720×1280 or 1080×1920.
2. Install the dependencies:
   ```
   py -3.13 -m venv .venv
   .venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu124
   .venv\Scripts\pip install -r requirements.txt
   ```
3. Calibrate. Open a Training Camp match, then run:
   ```
   .venv\Scripts\python tools/calibrate.py
   ```
   Open `calib/overlay.png`. Edit `arena`, `card_slots`, `card_size` and `elixir_bar` in `config.json` until the overlay lines up: the grid should cover the arena, the yellow boxes the 4 cards, and the magenta box the elixir bar. Re-run until it fits.
4. Capture result templates. On a **victory** screen, run:
   ```
   .venv\Scripts\python tools/calibrate.py --template win --box x0 y0 x1 y1
   ```
   Do the same on a **defeat** screen with `--template loss`. Pick a box around the "Winner!" banner. It appears in a different position on victory and defeat, so each template only matches its own result.
5. Fix `restart_sequence` in `config.json`. These are the taps that go from the results screen to a new Training Camp match.
6. Check touch capture by running `.venv\Scripts\python record.py --probe` and clicking on cards and tiles. If the coordinates are wrong, flip `touch_swap_xy` / `touch_flip_x` / `touch_flip_y`.

## The 24-hour run
```
.venv\Scripts\python dashboard.py                                         # keep open: http://127.0.0.1:8050
.venv\Scripts\python record.py                                            # play 20-40 Training Camp matches
.venv\Scripts\python train_bc.py --epochs 30                              # a few minutes on an RTX 4050
.venv\Scripts\python evaluate.py --every 5 --matches 3                    # win rate: epoch 1 → final
.venv\Scripts\python train_rl.py --init runs/ckpt/bc_best.pt --updates 40 # leave running
.venv\Scripts\python play.py --ckpt runs/ckpt/rl_latest.pt                # live judging
```
`smoke_test.py` checks the whole pipeline offline on synthetic data. It needs no emulator.

## Development
```
.venv\Scripts\pip install -r requirements-dev.txt
.venv\Scripts
uff check .                       # lint, including bandit security rules
.venv\Scripts\pytest -q --cov=crbot             # 66 offline tests, no emulator needed
.venv\Scripts\python tools/bench_latency.py      # per-tick latency -> runs/latency.json
.venv\Scripts\pip-audit -r requirements.txt     # known-vulnerable dependencies
```
CI runs all four on every push.

## Notes
* Expect noisy behaviour after one day of data. Aim for at least 30 matches recorded with **one fixed deck**, and play deliberate counters, such as a defending troop placed in the centre to pull a push. The agent learns what you show it.
* Use Training Camp or Friendly Battles on a test account only. Supercell's terms forbid automated play in ladder matches.
