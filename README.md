# CRNet: a Clash Royale agent trained from blank weights

[![ci](https://github.com/VKS4444/CRNet/actions/workflows/ci.yml/badge.svg)](https://github.com/VKS4444/CRNet/actions/workflows/ci.yml)

**Judges:** [EVALUATION.md](EVALUATION.md) maps every requirement and criterion (alignment, quality, security, efficiency, testing, accessibility) to code and evidence. Security details: [SECURITY.md](SECURITY.md).

This is a compact deep-learning agent (about 2M parameters, under the 10M cap) that plays Clash Royale in BlueStacks in real time. It sees only screen pixels and acts only by tapping through ADB. It uses no pre-trained models and no external AI APIs.

```
BlueStacks ──adb screenrecord (H.264)──► vision.py ──► CRNet ──► card + tile ──adb drag──► BlueStacks
                                            │                         │
                                            └── runs/live.json ◄──────┘──► dashboard.py (heatmap, win rate, Start/Stop)
```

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
1. **Imitation learning** (`train_bc.py`, default `--pattern "teacher2_*.npz,video_*.npz"`). The agent clones the demonstrated card and tile choices; winning matches count 3×. Mirroring left↔right doubles the data.
2. **Reinforcement learning** (`train_rl.py`). PPO runs in live Training Camp matches, starting from the BC checkpoint. The reward is ±1 for a win or loss, with a small penalty for leaking elixir. A KL anchor keeps the agent close to the BC policy.
3. **Evaluation** (`evaluate.py --baseline --every 5`). The untrained net (epoch 0) and each checkpoint play N matches; win rate and its 95% Wilson interval go to `runs/winrate.jsonl` and the dashboard.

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
.venv\Scriptsuff check .                       # lint, including bandit security rules
.venv\Scripts\pytest -q --cov=crbot             # 54 offline tests, no emulator needed
.venv\Scripts\python tools/bench_latency.py      # per-tick latency -> runs/latency.json
.venv\Scripts\pip-audit -r requirements.txt     # known-vulnerable dependencies
```
CI runs all four on every push.

## Notes
* Expect noisy behaviour after one day of data. Aim for at least 30 matches recorded with **one fixed deck**, and play deliberate counters, such as a defending troop placed in the centre to pull a push. The agent learns what you show it.
* Use Training Camp or Friendly Battles on a test account only. Supercell's terms forbid automated play in ladder matches.
