#!/usr/bin/env bash

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

dataset="${1:?dataset is required}"
device="${2:-0}"
seed_start="${3:-2026}"
eval_models="${4:-CNNBN}"
spc_override="${5:-}"
run_suffix_override="${6:-}"

common=(
  --imbalance_ratio 1.0
  --dataset "$dataset"
  --model CNNBN
  --eval_models "$eval_models"
  --seed_start "$seed_start"
  --motifcond 1
  --norm 1
  --device "$device"
  --inputaug raw
  --teacher_run_suffix __base__
)

case "$dataset" in
  FacesUCR)
    spcs=(1 5 10)
    prototype_counts="100"
    lr_r="1e-4"
    re_epochs="1000"
    lr_stu="1e-2"
    strain_epochs="150"
    lr_teacher="1e-2"
    lambda_local_start="na"
    lambda_local_end="na"
    lambda_shape_syn="0.0"
    extra=(
      --prototype_counts 100
      --prototype_length_ratios 0.05,0.08,0.11,0.14,0.17,0.20
      --prototype_mode univariate
      --prototype_similarity neg_l2
      --re_epochs 1000
      --lr_r 1e-4
      --ttrain_epochs 150
      --teacher_pretrain 1
      --lr_stu 1e-2
      --strain_epochs 150
      --lr_teacher 1e-2
      --lambda_shape_syn 0.0
    )
    ;;
  har)
    spcs=(1 5 10 50 100 200 500)
    prototype_counts="20"
    lr_r="1e-3"
    re_epochs="1500"
    lr_stu="5e-3"
    strain_epochs="100"
    lr_teacher="1e-4"
    lambda_local_start="0.001"
    lambda_local_end="0.002"
    lambda_shape_syn="0.0"
    extra=(
      --prototype_counts 20
      --prototype_length_ratios 0.08,0.12,0.15,0.19,0.23
      --prototype_mode univariate
      --prototype_similarity neg_l2
      --re_epochs 1500
      --lr_r 1e-3
      --ttrain_epochs 100
      --teacher_pretrain 1
      --lr_stu 5e-3
      --strain_epochs 100
      --lr_teacher 1e-4
      --lambda_global 0.0
      --lambda_local_start 0.001
      --lambda_local_end 0.002
      --lambda_shape 0.01
      --lambda_div 0.001
      --lambda_shape_syn 0.0
    )
    ;;
  electric)
    spcs=(1 5 10 50 100 200 500)
    prototype_counts="100"
    lr_r="0.05"
    re_epochs="2000"
    lr_stu="5e-4"
    strain_epochs="100"
    lr_teacher="1e-4"
    lambda_local_start="0.001"
    lambda_local_end="0.001"
    lambda_shape_syn="0.001"
    extra=(
      --prototype_counts 100
      --prototype_length_ratios 0.05,0.10,0.15,0.20,0.25
      --prototype_mode univariate
      --prototype_similarity neg_l2
      --re_epochs 2000
      --lr_r 0.05
      --ttrain_epochs 100
      --teacher_pretrain 1
      --lr_stu 5e-4
      --strain_epochs 100
      --lr_teacher 1e-4
      --lambda_local_start 0.001
      --lambda_local_end 0.001
      --lambda_shape_syn 0.001
    )
    ;;
  TwoPatterns)
    spcs=(1 5 10 50 100 200 500)
    prototype_counts="100"
    lr_r="1e-4"
    re_epochs="1000"
    lr_stu="1e-2"
    strain_epochs="150"
    lr_teacher="1e-2"
    lambda_local_start="na"
    lambda_local_end="na"
    lambda_shape_syn="0.0"
    extra=(
      --prototype_counts 100
      --prototype_length_ratios 0.05,0.08,0.11,0.14,0.17,0.20
      --prototype_mode univariate
      --prototype_similarity neg_l2
      --re_epochs 1000
      --lr_r 1e-4
      --ttrain_epochs 150
      --teacher_pretrain 1
      --lr_stu 1e-2
      --strain_epochs 150
      --lr_teacher 1e-2
      --lambda_shape_syn 0.0
    )
    ;;
  Pedestrian)
    spcs=(5 10 20)
    prototype_counts="na"
    lr_r="0.001"
    re_epochs="1000"
    lr_stu="1e-3"
    strain_epochs="100"
    lr_teacher="1e-5"
    lambda_local_start="na"
    lambda_local_end="na"
    lambda_shape_syn="na"
    extra=(
      --re_epochs 1000
      --lr_r 0.001
      --ttrain_epochs 100
      --teacher_pretrain 1
      --lr_stu 1e-3
      --strain_epochs 100
      --lr_teacher 1e-5
      --use_pre_syn_data 1
      --syn_data_seed_mode per_seed
    )
    ;;
  Tiselac)
    spcs=(1 5 10 20 50 100 200 500)
    prototype_counts="100"
    lr_r="1e-5"
    re_epochs="1000"
    lr_stu="5e-4"
    strain_epochs="50"
    lr_teacher="1e-4"
    lambda_local_start="0.0001"
    lambda_local_end="0.001"
    lambda_shape_syn="0.001"
    extra=(
      --prototype_counts 100
      --prototype_length_ratios 0.14,0.2,0.26
      --prototype_mode univariate
      --prototype_similarity neg_l2
      --re_epochs 1000
      --lr_r 1e-5
      --ttrain_epochs 100
      --teacher_pretrain 1
      --lr_stu 5e-4
      --strain_epochs 50
      --lr_teacher 1e-4
      --lambda_local_start 0.0001
      --lambda_local_end 0.001
      --lambda_shape_syn 0.001
      --use_pre_syn_data 0
    )
    ;;
  sleep)
    spcs=(10 20 50)
    prototype_counts="100"
    lr_r="0.01"
    re_epochs="2000"
    lr_stu="5e-5"
    strain_epochs="100"
    lr_teacher="1e-5"
    lambda_local_start="0.001"
    lambda_local_end="0.002"
    lambda_shape_syn="0.001"
    extra=(
      --num_processes 64
      --prototype_counts 100
      --prototype_length_ratios 0.08,0.12,0.15,0.19,0.23,0.27,0.31
      --prototype_mode univariate
      --prototype_similarity neg_l2
      --re_epochs 2000
      --lr_r 0.01
      --ttrain_epochs 150
      --teacher_pretrain 1
      --lr_stu 5e-5
      --strain_epochs 100
      --lr_teacher 1e-5
      --lambda_local_start 0.001
      --lambda_local_end 0.002
      --lambda_shape_syn 0.001
    )
    ;;
  *)
    echo "unsupported dataset: $dataset" >&2
    exit 1
    ;;
esac

if [[ -n "$spc_override" ]]; then
  spcs=("$spc_override")
fi

run_suffix="${run_suffix_override:-${dataset}_prototype_redo_$(date -u +%Y%m%dT%H%M%SZ)}"

log_dir="logs/CNNBN/${dataset}"
mkdir -p "$log_dir"

for spc in "${spcs[@]}"; do
  log_path="${log_dir}/${dataset}_motifcond_spc=${spc}_eval=${eval_models//,/+}_seed=${seed_start}_pc=${prototype_counts}_lrr=${lr_r}_reepochs=${re_epochs}_lrstu=${lr_stu}_strainepochs=${strain_epochs}_lrteacher=${lr_teacher}_lls=${lambda_local_start}_lle=${lambda_local_end}_lshapesyn=${lambda_shape_syn}_${run_suffix}.log"
  python -u main.py "${common[@]}" --spc "$spc" --run_suffix "$run_suffix" "${extra[@]}" > "$log_path" 2>&1
  echo "wrote $log_path"
done
