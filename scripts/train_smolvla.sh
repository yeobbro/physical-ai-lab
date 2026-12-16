#!/usr/bin/env bash
# Fine-tune SmolVLA (pretrained lerobot/smolvla_base) on one dataset.
#   scripts/train_smolvla.sh <dataset_root> <run_id> [steps] [batch] [device]
# Results go to outputs/<run_id>/. Nothing is uploaded anywhere.
# Our single camera is given the first of the three camera names the base
# model expects; the other two are left out (configs/smolvla.yaml: empty_cameras).
set -euo pipefail
DATA="${1:?dataset root, e.g. data/clean_v1}"
RUN_ID="${2:?run id, e.g. smolvla_clean200}"
CONFIG="configs/smolvla.yaml"
read_cfg() { grep -E "^$1:" "$CONFIG" | awk '{print $2}'; }
STEPS="${3:-$(read_cfg steps)}"
BATCH="${4:-$(read_cfg batch_size)}"
DEVICE="${5:-$(read_cfg device)}"
OUT="outputs/${RUN_ID}"
if [ -e "$OUT" ]; then echo "error: $OUT already exists; pick a new run id" >&2; exit 1; fi

uv run lerobot-train \
  --dataset.repo_id="local/$(basename "$DATA")" \
  --dataset.root="$DATA" \
  --policy.path=lerobot/smolvla_base \
  --policy.device="$DEVICE" \
  --policy.empty_cameras="$(read_cfg empty_cameras)" \
  --policy.push_to_hub=false \
  --trackio.push_to_hub=false \
  --rename_map='{"observation.images.front": "observation.images.camera1"}' \
  --steps="$STEPS" \
  --batch_size="$BATCH" \
  --save_freq="$(read_cfg save_freq)" \
  --num_workers="$(read_cfg num_workers)" \
  --log_freq=10 \
  --output_dir="$OUT"
