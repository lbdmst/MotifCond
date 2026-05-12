#!/usr/bin/env bash

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root/TimeSeriesCond"

dataset="${1:?dataset is required}"
device="${2:-0}"
seed_start="${3:-1}"
model="${4:-CNNBN}"

case "$dataset" in
  FacesUCR|har|electric|TwoPatterns)
    spcs=(1 5 10)
    ;;
  sleep|Tiselac|Pedestrian)
    spcs=(1 10 20 50)
    if [[ "$dataset" == "Pedestrian" ]]; then
      spcs=(1 5 10 20 50)
    fi
    ;;
  *)
    echo "unsupported dataset: $dataset" >&2
    exit 1
    ;;
esac

for spc in "${spcs[@]}"; do
  for seed in "$seed_start" "$((seed_start + 1))" "$((seed_start + 2))"; do
    CUDA_VISIBLE_DEVICES="$device" python coreset_selection.py --dataset "$dataset" --ipc "$spc" --model "$model" --seed "$seed"
  done
done
