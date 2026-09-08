#!/usr/bin/env bash
# Run representative baselines for sub-class unlearning (CIFAR-20 / ResNet18).
set -euo pipefail
source "$(dirname "$0")/_common.sh"

SEED=${SEED:-0}
NET=ResNet18
DATASET=Cifar20
FORGET_CLASS=${FORGET_CLASS:-71}
B=256

run() {
  python runners/sub.py --seed "$SEED" -net "$NET" -forget_class "$FORGET_CLASS" -dataset "$DATASET" "$@"
}

run -method finetune -b "$B" -lr 1e-2 -epochs 10 -model_name "$NET"
run -method NegativeGradient -b "$B" -lr 1e-3 -epochs 10 -model_name "$NET" \
  -wd_unlearn 5e-4 -target_accuracy 0.01 -mode CR
run -method RandomLabels -b "$B" -lr 1e-3 -epochs 10 -model_name "$NET" \
  -wd_unlearn 5e-4 -target_accuracy 0.01 -mode CR
run -method badteacher -b "$B" -lr 1e-3 -epochs 3 -model_name "$NET" -temperature 1
run -method scrub -b "$B" -lr 5e-4 -epochs 5 -model_name "$NET" \
  -wd 5e-4 -alpha 0.5 -gamma 0.99 -msteps 3 -temperature 1
run -method salun -b "$B" -lr 1e-2 -epochs 5 -model_name "$NET" -salun_th 0.6
run -method ssd -b "$B" -lr 1e-3 -epochs 1 -model_name "$NET" \
  -dampening_constant 1 -selection_weighting 50
run -method lotus -b "$B" -lr 1e-3 -epochs 5 -model_name "$NET" \
  -alpha 4 -subset_size 0.3 -weight_decay 5e-4 -prob_transformer gumbel-softmax -stop_threshold 0.5
run -method munba -b "$B" -lr 1e-3 -epochs 5 -model_name "$NET"
