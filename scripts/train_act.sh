#!/usr/bin/env bash
# Train the ACT baseline on one dataset.
#   scripts/train_act.sh <dataset_root> <run_id> [steps]
# Results go to outputs/<run_id>/. Training logs stay on this machine
# (--trackio.push_to_hub=false): by default LeRobot would upload them to the
# logged-in Hugging Face account.
set -euo pipefail
DATA="${1:?dataset root, e.g. data/clean_v1}"
RUN_ID="${2:?run id, e.g. act_clean200}"
CONFIG="configs/act_baseline.yaml"
read_cfg() { grep -E "^$1:" "$CONFIG" | awk '{print $2}'; }
STEPS="${3:-$(read_cfg steps)}"
OUT="outputs/${RUN_ID}"
if [ -e "$OUT" ]; then echo "error: $OUT already exists; pick a new run id" >&2; exit 1; fi

uv run lerobot-train \
  --dataset.repo_id="local/$(basename "$DATA")" \
  --dataset.root="$DATA" \
  --policy.type=act \
  --policy.device="$(read_cfg device)" \
  --policy.push_to_hub=false \
  --trackio.push_to_hub=false \
  --steps="$STEPS" \
  --batch_size="$(read_cfg batch_size)" \
  --save_freq="$(read_cfg save_freq)" \
  --num_workers="$(read_cfg num_workers)" \
  --log_freq=500 \
  --output_dir="$OUT"
