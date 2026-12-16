#!/usr/bin/env bash
# Zip one dataset for uploading to your own (private) Google Drive.
#   scripts/pack_for_cloud.sh data/clean_v1   ->  outputs/cloud/clean_v1.zip
set -euo pipefail
DATA="${1:?dataset root, e.g. data/clean_v1}"
NAME="$(basename "$DATA")"
[ -f "$DATA/meta/info.json" ] || { echo "error: $DATA is not a dataset" >&2; exit 1; }
mkdir -p outputs/cloud
OUT="$PWD/outputs/cloud/$NAME.zip"
[ ! -e "$OUT" ] || { echo "error: $OUT already exists" >&2; exit 1; }
(cd "$(dirname "$DATA")" && zip -qr "$OUT" "$NAME" -x "$NAME/.viewer_cache/*" "$NAME/quality.jsonl" "$NAME/overrides.json" "$NAME/labels.jsonl")
echo "wrote $OUT ($(du -h "$OUT" | cut -f1))"
