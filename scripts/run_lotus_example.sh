#!/usr/bin/env bash
# Example: LoTUS machine unlearning (after pip install -e . and preparing data/ + ckp/).
# Usage from repository root: bash scripts/run_lotus_example.sh

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

subset_size=0.3
weight_decay=5e-4
prob_transformer=gumbel-softmax
seed=0

for alpha in 4 8 16; do
  stop_threshold=0.5
  python runners/full.py \
    --seed "$seed" \
    -net ResNet18 \
    -dataset Cifar100 \
    -forget_class 69 \
    -method lotus \
    -b 256 \
    -lr 0.0001 \
    -epochs 10 \
    -alpha "$alpha" \
    -subset_size "$subset_size" \
    -weight_decay "$weight_decay" \
    -prob_transformer "$prob_transformer" \
    -stop_threshold "$stop_threshold"
done
