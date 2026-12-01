#!/usr/bin/env bash
set -euo pipefail
data="${1:-configs/datasets/cifar100.yaml}"
out="${2:-output/intermodal_fm/$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$out"
for exp in bimc bimc_inter_fm bimc_ensemble bimc_inter_fm_ensemble bimc_inter_fm_keep_base; do
  python -u main.py --data_cfg "$data" --train_cfg "configs/trainers/$exp.yaml" --use_swanlab --swanlab_experiment "$exp" 2>&1 | tee "$out/$exp.log"
done
