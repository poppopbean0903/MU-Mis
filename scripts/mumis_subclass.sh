#!/usr/bin/env bash
# MUMIS -- sub-class unlearning (sub.py).
# Example: forget subclass 71 ("sea") within CIFAR-20 super-classes on ResNet18.
set -euo pipefail
source "$(dirname "$0")/_common.sh"

SEED=${SEED:-0}
NET=${NET:-ResNet18}
DATASET=${DATASET:-Cifar20}
FORGET_CLASS=${FORGET_CLASS:-71}
B=${B:-256}
LR=${LR:-1e-4}
EPOCHS=${EPOCHS:-50}
STOP_TH=${STOP_TH:-0.9}
NORM=${NORM:-fro}

python runners/sub.py --seed $SEED -net $NET -forget_class $FORGET_CLASS -dataset $DATASET \
    -method mumis -b $B -lr $LR -epochs $EPOCHS \
    -stop_threshold $STOP_TH -model_name $NET -norm_type $NORM
