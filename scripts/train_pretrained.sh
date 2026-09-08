#!/usr/bin/env bash
# Train the reference (pre-trained) model that will later be unlearned.
# Output: ckp/${NET}-${DATASET}.pth
set -euo pipefail
source "$(dirname "$0")/_common.sh"

SEED=${SEED:-0}
NET=${NET:-ResNet18}
DATASET=${DATASET:-Cifar100}
FORGET_CLASS=${FORGET_CLASS:-0}
B=${B:-256}
LR=${LR:-0.1}
EPOCHS=${EPOCHS:-30}

python runners/full.py --seed $SEED -net $NET -forget_class $FORGET_CLASS -dataset $DATASET \
    -method pretrain -b $B -lr $LR -epochs $EPOCHS -model_name $NET
