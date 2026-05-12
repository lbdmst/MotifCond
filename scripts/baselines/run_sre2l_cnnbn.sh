#!/usr/bin/env bash

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

dataset="${1:?dataset is required}"
device="${2:-0}"
seed_start="${3:-2026}"
spc_override="${4:-}"

base=(
  --imbalance_ratio 1.0
  --dataset "$dataset"
  --model CNNBN
  --seed_start "$seed_start"
  --motifcond 0
  --norm 1
  --device "$device"
  --inputaug raw
)

case "$dataset" in
  FacesUCR)
    spcs=(1 5 10)
    extra=(--re_epochs 2000 --lr_r 0.01 --ttrain_epochs 100 --lr_stu 1e-3 --strain_epochs 100 --lr_teacher 1e-3)
    ;;
  TwoPatterns)
    spcs=(1 5 10 50 100 200 500)
    extra=(--re_epochs 1000 --lr_r 5e-4 --ttrain_epochs 100 --lr_stu 0.01 --strain_epochs 200 --lr_teacher 1e-3)
    ;;
  har)
    spcs=(1 5 10 50 100 200 500)
    extra=(--re_epochs 1500 --lr_r 0.001 --ttrain_epochs 100 --lr_stu 5e-3 --strain_epochs 100 --lr_teacher 1e-4)
    ;;
  electric)
    spcs=(1 5 10 50 100 200 500)
    extra=(--re_epochs 2000 --lr_r 0.35 --ttrain_epochs 50 --lr_stu 1e-3 --strain_epochs 100 --lr_teacher 1e-4)
    ;;
  Tiselac)
    spcs=(1 5 10 20 50 100 200 500)
    extra=(--re_epochs 2000 --lr_r 0.2 --ttrain_epochs 100 --lr_stu 1e-4 --strain_epochs 100 --lr_teacher 1e-4)
    ;;
  Pedestrian)
    spcs=(1 5 10 20 50)
    extra=(--re_epochs 1000 --lr_r 0.001 --ttrain_epochs 100 --lr_stu 1e-3 --strain_epochs 100 --lr_teacher 1e-5)
    ;;
  sleep)
    spcs=(10 20 50)
    extra=(--num_processes 64 --re_epochs 2000 --lr_r 0.01 --ttrain_epochs 150 --lr_stu 5e-5 --strain_epochs 100 --lr_teacher 1e-5)
    ;;
  *)
    echo "unsupported dataset: $dataset" >&2
    exit 1
    ;;
esac

if [[ -n "$spc_override" ]]; then
  spcs=("$spc_override")
fi

log_dir="logs/CNNBN/${dataset}"
mkdir -p "$log_dir"

for spc in "${spcs[@]}"; do
  log_path="${log_dir}/${dataset}_sre2l_spc=${spc}_seed=${seed_start}.log"
  python -u main.py "${base[@]}" --spc "$spc" "${extra[@]}" > "$log_path" 2>&1
  echo "wrote $log_path"
done
