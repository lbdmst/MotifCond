#!/usr/bin/env bash

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root/TimeSeriesCond"

dataset="${1:?dataset is required}"
spc="${2:?spc is required}"
device="${3:-0}"
seed="${4:-7}"

python DCDDM_distill.py \
  --framework DCDDM \
  --dataset "$dataset" \
  --model CNNBN \
  --ipc "$spc" \
  --device "cuda:${device}" \
  --seed "$seed"
