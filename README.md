# physical-ai-lab

A small end-to-end robot-learning loop in simulation: generate demonstrations, check their quality, train a policy, evaluate it. Everything runs on a Mac (Apple Silicon); no robot hardware and no cloud.

Task: an SO-101 arm picks up a red cylinder in MuJoCo.

## Result so far

Same model (ACT), same training settings, 100 evaluation rollouts each on unseen object positions.

| training data | episodes | success | 95% interval |
|---|---|---|---|
| clean demonstrations | 200 | 84/100 | 75.6% – 89.9% |
| raw (30% defective) | 200 | 10/100 | 5.5% – 17.4% |
| raw, filtered by the quality checker | 140 | 88/100 | 80.2% – 93.0% |

The quality checker never sees simulator ground truth, only the recorded video and joint values. On held-out data it caught 30/30 defective episodes with 0/70 false alarms. The thresholds were tuned on the same raw set that was then filtered, where the checker removed all 60 defective episodes, so the third row is the perfect-filter case. The planted defects are clearer than real ones; see the stage notes for what these numbers do and do not show.

## Stage notes (Korean)

- `docs/stages/01-generate.md` — environment, scripted expert, defect injection
- `docs/stages/02-quality.md` — automatic checks and the review web page
- `docs/stages/03-baseline.md` — ACT baseline and the effect of cleaning
- `docs/decisions/stage0.md` — environment decisions
- `docs/superpowers/specs/` — overall design

## Reproduce

```bash
uv sync
export MUJOCO_GL=glfw
uv run python scripts/stage0_smoke.py
uv run pytest
```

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

Print the comparison table from `runs/`:

```bash
uv run python -m minivla.runs table
```
