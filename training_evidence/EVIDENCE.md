# Training evidence

Everything here is regenerated from the run logs by `python tools/bench_latency.py`,
`python evaluate_offline.py` and `python tools/build_evidence.py`. Raw files: [`evidence.json`](evidence.json),
[`../runs/metrics.jsonl`](../runs/metrics.jsonl), [`../runs/offline_eval.json`](../runs/offline_eval.json),
[`../runs/latency.json`](../runs/latency.json).

## Data

| Source | Matches | Use |
|---|---|---|
| Scripted teacher v2 (Giant beatdown) in live Training Camp, `teacher2_*.npz` | 18 | train / held-out |
| Gameplay video, plays recovered by `learn_video.py`, `video_*.npz` | 5 | train / held-out |
| Scripted teacher v1, `teacher_*.npz` | 18 | training only |

Held-out: 3 matches (2 video, 1 teacher v2), 964 decision ticks, 71 card plays, chosen by a fixed seed
(`crbot/evaluation.py::heldout_split`) and never trained on.

## 1. Imitation training from blank weights

![imitation training](charts/01_imitation_training.png)

Training loss falls steadily. Held-out accuracy rises over the first ~5 epochs, then the model starts to fit the
training matches more than the game (held-out loss climbs). `bc_best.pt` is the epoch with the lowest held-out
loss (epoch 5).

## 2. Epoch 0 → final on held-out matches, vs baselines

![held-out by epoch](charts/02_heldout_by_epoch.png)
![final vs baselines](charts/03_final_vs_baselines.png)

| Policy | Card slot | Tile top-5 | Within 2 tiles | Tile error |
|---|---|---|---|---|
| Random | 25.4% | 2.8% | 2.8% | 12.85 |
| Naive bot (most common move) | 29.6% | 19.7% | 23.9% | 5.02 |
| CRNet epoch 0 (blank) | 33.8% | 0.0% | 0.0% | 17.99 |
| CRNet epoch 1 | 33.8% | 5.6% | 7.0% | 6.59 |
| **CRNet final (epoch 5)** | **63.4%** | **26.8%** | **25.4%** | **4.09** |
| CRNet epoch 30 | 54.9% | 21.1% | 26.8% | 4.41 |

## 3. Live Training Camp

![teacher live](charts/04_live_teacher_training_camp.png)

The scripted teacher whose matches CRNet imitates: 9 W – 4 L – 5 D over 18 live matches against the Trainer bot
(50%, Wilson 95% CI 29–71%). CRNet's own per-checkpoint live win rate is measured with
`python evaluate.py --baseline --every 5 --matches 3`. Results land in `runs/winrate.jsonl`, in
`evidence.json` → `live_training_camp.crnet`, and on the dashboard.

## 4. Submission checkpoint

`runs/ckpt/bc_best.pt`, SHA-256 in `evidence.json` → `submission_checkpoint`.
