#!/usr/bin/env bash

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

dataset="Pedestrian"
device="${1:-0}"
seed_start="${2:-2026}"
eval_models="${3:-CNNBN}"
num_eval="${4:-3}"
spc_override="${5:-}"
run_suffix_override="${6:-}"

common=(
  --imbalance_ratio 1.0
  --dataset "$dataset"
  --model CNNBN
  --eval_models "$eval_models"
  --seed_start "$seed_start"
  --num_eval "$num_eval"
  --motifcond 1
  --norm 1
  --device "$device"
  --inputaug raw
  --teacher_run_suffix __base__
)

spcs=(5 10 20)
prototype_counts="na"
lr_r="0.001"
re_epochs="1000"
ttrain_epochs="100"
lr_stu="1e-3"
strain_epochs="100"
lr_teacher="1e-5"
teacher_pretrain="1"
use_pre_syn_data="1"
syn_data_seed_mode="per_seed"
lambda_local_start="na"
lambda_local_end="na"
lambda_shape_syn="na"
extra=(
  --re_epochs "$re_epochs"
  --lr_r "$lr_r"
  --ttrain_epochs "$ttrain_epochs"
  --teacher_pretrain "$teacher_pretrain"
  --lr_stu "$lr_stu"
  --strain_epochs "$strain_epochs"
  --lr_teacher "$lr_teacher"
  --use_pre_syn_data "$use_pre_syn_data"
  --syn_data_seed_mode "$syn_data_seed_mode"
)

if [[ -n "$spc_override" ]]; then
  spcs=("$spc_override")
fi

run_suffix="${run_suffix_override:-${dataset}_prototype_redo_$(date -u +%Y%m%dT%H%M%SZ)}"

log_dir="logs/CNNBN/${dataset}"
mkdir -p "$log_dir"

for spc in "${spcs[@]}"; do
  log_path="${log_dir}/${dataset}_motifcond_spc=${spc}_eval=${eval_models//,/+}_seed=${seed_start}_neval=${num_eval}_pc=${prototype_counts}_lrr=${lr_r}_reepochs=${re_epochs}_lrstu=${lr_stu}_strainepochs=${strain_epochs}_lrteacher=${lr_teacher}_lls=${lambda_local_start}_lle=${lambda_local_end}_lshapesyn=${lambda_shape_syn}_${run_suffix}.log"
  python -u main.py "${common[@]}" --spc "$spc" --run_suffix "$run_suffix" "${extra[@]}" > "$log_path" 2>&1
  echo "wrote $log_path"
done
