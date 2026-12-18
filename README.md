# physical-ai-lab

A small end-to-end robot-learning loop in simulation: generate demonstrations, check their quality, train a policy, evaluate it, make inference faster. Everything runs on one Mac (M1 Pro, 16 GB); no robot hardware, no cloud (a Colab notebook is included but unused). This repository has the code, the run records and the documents; the datasets and the trained checkpoints are files of the [v1.0 release](https://github.com/yeobbro/physical-ai-lab/releases/tag/v1.0).

Task: an SO-101 arm picks up a red cylinder in MuJoCo.

- **Report (Korean): [`docs/REPORT.md`](docs/REPORT.md)** — the whole project in about ten minutes.
- **Demo video (145 s, Korean captions, no sound)**: preview below; [full-quality mp4](https://github.com/yeobbro/physical-ai-lab/releases/download/v1.0/mini-vla-loop.mp4).

[![Demo video preview](docs/media/demo.gif)](https://github.com/yeobbro/physical-ai-lab/releases/download/v1.0/mini-vla-loop.mp4)

## Results

Every number is successes out of 100 evaluation rollouts on object positions never used for training, with a 95% Wilson interval. Overlapping intervals are reported as "no difference".

| what is compared | condition | success | 95% interval |
|---|---|---|---|
| data cleaning (ACT) | 200 demonstrations, 30% defective | 10/100 | 5.5% – 17.4% |
| | the same set filtered by the quality checker (140) | 88/100 | 80.2% – 93.0% |
| | 200 clean demonstrations | 84/100 | 75.6% – 89.9% |
| model (200 clean demonstrations) | ACT | 84/100 | 75.6% – 89.9% |
| | SmolVLA, default inference | 51/100 | 41.3% – 60.6% |
| faster SmolVLA inference, no retraining | 1 denoising step | 41/100 | 31.9% – 50.8% |
| | 1 denoising step, re-plan every 10 steps | 67/100 | 57.3% – 75.4% |

Written for this project: the scripted expert and defect injection (`expert.py`, `generate.py`, `defects.py`), the quality checker and its review page (`quality/`), the evaluation and timing tool (`evaluate.py`), the run records and tables (`runs.py`), the demo video builder (`video.py`). Used as they are: MuJoCo, the SO-101 model, LeRobot's dataset format, training code, ACT and SmolVLA.

### Effect of cleaning the data

Same model (ACT), same training settings, 100 evaluation rollouts each on unseen object positions.

| training data | episodes | success | 95% interval |
|---|---|---|---|
| clean demonstrations | 200 | 84/100 | 75.6% – 89.9% |
| raw (30% defective) | 200 | 10/100 | 5.5% – 17.4% |
| raw, filtered by the quality checker | 140 | 88/100 | 80.2% – 93.0% |

The quality checker never sees simulator ground truth, only the recorded video and joint values. On held-out data it caught 30/30 defective episodes with 0/70 false alarms. The thresholds were tuned on the same raw set that was then filtered, where the checker removed all 60 defective episodes, so the third row is the perfect-filter case. The planted defects are clearer than real ones; see the stage notes for what these numbers do and do not show.

### ACT vs. fine-tuned SmolVLA

Same 100 evaluation positions. SmolVLA was fine-tuned on the Mac for 30,000 steps at batch 8, which is about 19% of the officially recommended amount (20,000 steps at batch 64); ACT got the budget fixed in stage 3 (50,000 steps at batch 8). So this compares what one laptop can do overnight, not the two architectures at their best.

| model | demonstrations | success | 95% interval |
|---|---|---|---|
| ACT | 200 | 84/100 | 75.6% – 89.9% |
| ACT | 50 | 68/100 | 58.3% – 76.3% |
| SmolVLA | 200 | 44/100 | 34.7% – 53.8% |
| SmolVLA | 50 | 37/100 | 28.2% – 46.8% |

At this budget ACT is ahead at both data sizes (intervals do not overlap). Within each model, 200 vs. 50 demonstrations overlap, so no data-size effect is claimed.

### Faster SmolVLA inference without retraining

Same SmolVLA checkpoint (200 demonstrations), same 100 evaluation positions, only the inference settings changed. The settings were picked by a rule fixed in advance, on separate positions (seeds from 200000). Times are medians on an M1 Pro (MPS).

| model | denoising steps | steps run per chunk | time per chunk | per control step | success | 95% interval |
|---|---|---|---|---|---|---|
| SmolVLA (default) | 10 | 50 | 359 ms | 7.2 ms | 51/100 | 41.3% – 60.6% |
| SmolVLA | 1 | 50 | 192 ms | 3.8 ms | 41/100 | 31.9% – 50.8% |
| SmolVLA | 1 | 10 | 186 ms | 18.6 ms | 67/100 | 57.3% – 75.4% |
| ACT | — | 100 | 23 ms | 0.2 ms | 84/100 | 75.6% – 89.9% |

One denoising step instead of ten makes a chunk 1.9x faster; the success intervals overlap, so no difference is claimed (the point estimate is 10 points lower). Re-planning every 10 steps instead of 50 raises success over the 50-step setting at one denoising step (intervals do not overlap) at 2.6x the default compute per control step; against the default its interval overlaps slightly. The first row is the same model and settings as the 44/100 above, re-measured with the model's random draws fixed. The simulator waits for the model, so these success rates do not include the effect of inference delay.

## Notes (Korean)

- `docs/REPORT.md` — final report
- `docs/reproduce.md` — the reproduction check from a fresh clone
- `docs/stages/01-generate.md` — environment, scripted expert, defect injection
- `docs/stages/02-quality.md` — automatic checks and the review web page
- `docs/stages/03-baseline.md` — ACT baseline and the effect of cleaning
- `docs/stages/04-vla.md` — SmolVLA fine-tuning and the comparison with ACT
- `docs/stages/05-lightweight.md` — faster SmolVLA inference without retraining
- `docs/decisions/stage0.md`, `stage4.md`, `stage5.md`, `stage6.md` — environment, training, selection and wrap-up decisions
- `docs/superpowers/specs/` — overall design

## Reproduce

```bash
uv sync
export MUJOCO_GL=glfw
uv run python scripts/stage0_smoke.py
uv run pytest
```

### Shortest path: download the checkpoints and re-run an evaluation

The release has one zip per trained checkpoint (`checkpoint_<run>.zip`: `act_clean200`, `act_raw`, `act_cleaned`, `act_clean50`, `smolvla_clean200`, `smolvla_clean50`) and per dataset (`data_<name>.zip`), plus `SHA256SUMS.txt`. Each unzips into `outputs/` or `data/` at the repository root. For example, ACT on 200 clean demonstrations (about 300 MB to download, about 3 minutes to evaluate on an M1 Pro):

```bash
BASE=https://github.com/yeobbro/physical-ai-lab/releases/download/v1.0
curl -LO $BASE/data_clean_v1.zip && unzip -q data_clean_v1.zip
curl -LO $BASE/checkpoint_act_clean200.zip && unzip -q checkpoint_act_clean200.zip
uv run python -m minivla.evaluate --checkpoint outputs/act_clean200/checkpoints/last/pretrained_model --data data/clean_v1 --n 100 --seed 100000 --run-id repro_act_clean200
uv run python -m minivla.runs check act_clean200_timed repro_act_clean200
```

The last command prints `same` (84/100 again), `within` (inside the recorded 95% interval; possible on other hardware) or fails. Use the released datasets for this: a regenerated dataset has identical videos and joint values but a different fingerprint (one metadata file lists its keys in another order), and the evaluator refuses data whose fingerprint differs from the recorded runs of that checkpoint.

### Everything from scratch

Generate data (each refuses to overwrite an existing directory):

```bash
uv run python -m minivla.generate --out data/clean_v1 --n 200 --defect-ratio 0 --seed 0
uv run python -m minivla.generate --out data/raw_v1 --n 200 --defect-ratio 0.3 --seed 1
uv run python -m minivla.generate --out data/holdout_v1 --n 100 --defect-ratio 0.3 --seed 2
```

Check quality, score the checker, write the filtered dataset:

```bash
uv run python -m minivla.quality.run --data data/holdout_v1 --config configs/quality.yaml --score
uv run python -m minivla.quality.run --data data/raw_v1 --config configs/quality.yaml --score --out data/cleaned_v1
```

Review episodes in the browser (http://127.0.0.1:8000):

```bash
uv run python -m minivla.quality.web --data data/raw_v1
```

Train (about 2 h 50 min each on an M1 Pro; logs stay local):

```bash
scripts/train_act.sh data/clean_v1 act_clean200
scripts/train_act.sh data/raw_v1 act_raw
scripts/train_act.sh data/cleaned_v1 act_cleaned
```

Evaluate (repeat for `act_raw` / `data/raw_v1` and `act_cleaned` / `data/cleaned_v1`):

```bash
uv run python -m minivla.evaluate --checkpoint outputs/act_clean200/checkpoints/last/pretrained_model --data data/clean_v1 --n 100 --seed 100000 --run-id act_clean200 --videos 6
```

Stage 4: 50-episode subset, ACT on it, SmolVLA on both sizes (about 15 h each on an M1 Pro; the first run downloads the base model from Hugging Face, nothing is uploaded):

```bash
uv run python -m minivla.subset --data data/clean_v1 --out data/clean50_v1 --n 50
scripts/train_act.sh data/clean50_v1 act_clean50
scripts/train_smolvla.sh data/clean_v1 smolvla_clean200 30000 8 mps
scripts/train_smolvla.sh data/clean50_v1 smolvla_clean50 30000 8 mps
```

Evaluate each the same way, e.g.:

```bash
uv run python -m minivla.evaluate --checkpoint outputs/smolvla_clean200/checkpoints/last/pretrained_model --data data/clean_v1 --n 100 --seed 100000 --run-id smolvla_clean200 --videos 6
```

Stage 5: the same checkpoint with other inference settings (about 5 to 8 minutes each). Seeds from 200000 are for choosing settings, 100000 for the reported numbers:

```bash
uv run python -m minivla.evaluate --checkpoint outputs/smolvla_clean200/checkpoints/last/pretrained_model --data data/clean_v1 --n 100 --seed 200000 --num-steps 1 --n-action-steps 10 --run-id sel_ns1_na10
uv run python -m minivla.evaluate --checkpoint outputs/smolvla_clean200/checkpoints/last/pretrained_model --data data/clean_v1 --n 100 --seed 100000 --num-steps 1 --n-action-steps 10 --run-id smolvla_clean200_replan --videos 4
```

Print the comparison tables from `runs/`:

```bash
uv run python -m minivla.runs table
uv run python -m minivla.runs speed
```

Check a repeated evaluation against the recorded one (exit code 0 if the count is the same or inside the recorded interval; it fails if the settings, checkpoint, training or data fingerprint differ). `docs/reproduce.md` has the full check from a fresh clone:

```bash
uv run python -m minivla.runs check act_clean200_timed repro_act_clean200
```

Build the demo video from the evaluation clips and datasets above (about 20 seconds; needs a font with Korean glyphs, by default the macOS system font, or pass `--font`):

```bash
uv run python -m minivla.video --storyboard configs/demo_video.yaml --out outputs/demo/mini-vla-loop.mp4
```

## License

MIT, see `LICENSE`. MuJoCo, LeRobot, the SO-101 model and the SmolVLA weights have their own licenses.
