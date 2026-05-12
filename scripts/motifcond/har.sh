#!/usr/bin/env bash

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

dataset="har"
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

spcs=(1 5 10 50 100 200 500)
prototype_counts="20"
prototype_length_ratios="0.08,0.12,0.15,0.19,0.23"
lr_r="1e-3"
re_epochs="1500"
ttrain_epochs="100"
lr_stu="5e-3"
strain_epochs="100"
lr_teacher="1e-4"
teacher_pretrain="1"
prototype_mode="univariate"
prototype_similarity="neg_l2"
lambda_global="0.0"
lambda_local_start="0.001"
lambda_local_end="0.002"
lambda_shape="0.01"
lambda_div="0.001"
lambda_shape_syn="0.0"
extra=(
  --prototype_counts "$prototype_counts"
  --prototype_length_ratios "$prototype_length_ratios"
  --prototype_mode "$prototype_mode"
  --prototype_similarity "$prototype_similarity"
  --re_epochs "$re_epochs"
  --lr_r "$lr_r"
  --ttrain_epochs "$ttrain_epochs"
  --teacher_pretrain "$teacher_pretrain"
  --lr_stu "$lr_stu"
  --strain_epochs "$strain_epochs"
  --lr_teacher "$lr_teacher"
  --lambda_global "$lambda_global"
  --lambda_local_start "$lambda_local_start"
  --lambda_local_end "$lambda_local_end"
  --lambda_shape "$lambda_shape"
  --lambda_div "$lambda_div"
  --lambda_shape_syn "$lambda_shape_syn"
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
