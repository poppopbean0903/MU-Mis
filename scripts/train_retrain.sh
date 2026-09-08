#!/usr/bin/env bash
# Gold-standard retrain (train only on the retain set), used as an upper-bound baseline.
set -euo pipefail
source "$(dirname "$0")/_common.sh"

SEED=${SEED:-0}
NET=${NET:-ResNet18}
DATASET=${DATASET:-Cifar100}
FORGET_CLASS=${FORGET_CLASS:-69}
B=${B:-256}
LR=${LR:-0.1}
EPOCHS=${EPOCHS:-30}

python runners/full.py --seed $SEED -net $NET -forget_class $FORGET_CLASS -dataset $DATASET \
    -method retrain -b $B -lr $LR -epochs $EPOCHS -model_name $NET
