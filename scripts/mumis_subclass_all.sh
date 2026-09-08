#!/usr/bin/env bash
# MUMIS on CIFAR-20 sub-classes: Lamp(40), Rocket(69), Sea(71).
# HPs from ICLR-repo reproduced runs (see outputs/subclass-*.csv).
set -euo pipefail
source "$(dirname "$0")/_common.sh"

SEED=${SEED:-0}
NET=${NET:-ResNet18}
DATASET=Cifar20
B=${B:-256}

run_mumis() {
  local fc=$1 lr=$2 st=$3 ep=$4
  echo "=== MUMIS CIFAR-20 forget_class=$fc lr=$lr stop=$st epochs=$ep ==="
  python runners/sub.py --seed "$SEED" -net "$NET" -forget_class "$fc" -dataset "$DATASET" \
    -method mumis -b "$B" -lr "$lr" -epochs "$ep" \
    -stop_threshold "$st" -model_name "$NET" -norm_type fro
}

run_mumis 40 5e-5 2 40
run_mumis 69 3e-5 3 40
run_mumis 71 1e-4 0.9 50
