#!/usr/bin/env bash

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root/DatasetCondensation"

dataset="${1:?dataset is required}"
device="${2:-0}"
model="${3:-CNNBN}"
method="DSA"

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

mkdir -p "logs/${method}"

for spc in "${spcs[@]}"; do
  log_path="logs/${method}/${model}_${dataset}_spc_${spc}_clean.log"
  python main.py --dataset "$dataset" --model "$model" --device "$device" --method "$method" --spc "$spc" > "$log_path" 2>&1
  echo "wrote $log_path"
done
