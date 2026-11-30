#!/usr/bin/env bash
set -euo pipefail
data="${1:-configs/datasets/cifar100.yaml}"
out="${2:-output/distribution_ablation/$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$out"
for exp in bimc dcdf dcdf_ridge distribution_prior_only distribution_full distribution_no_anchor; do
  python -u main.py --data_cfg "$data" --train_cfg "configs/trainers/$exp.yaml" 2>&1 | tee "$out/$exp.log"
done
