#!/usr/bin/env bash
# MUMIS -- class-wise unlearning (full.py).
# Example: forget class 69 ("rocket") in CIFAR-100 on ResNet18.
set -euo pipefail
source "$(dirname "$0")/_common.sh"

SEED=${SEED:-0}
NET=${NET:-ResNet18}
DATASET=${DATASET:-Cifar100}
FORGET_CLASS=${FORGET_CLASS:-69}
B=${B:-256}
LR=${LR:-7e-5}
EPOCHS=${EPOCHS:-50}
STOP_TH=${STOP_TH:-1.45}
NORM=${NORM:-fro}

python runners/full.py --seed $SEED -net $NET -forget_class $FORGET_CLASS -dataset $DATASET \
    -method mumis -b $B -lr $LR -epochs $EPOCHS \
    -stop_threshold $STOP_TH -model_name $NET -norm_type $NORM
