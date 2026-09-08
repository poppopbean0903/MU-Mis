#!/usr/bin/env bash
# Tiny-ImageNet full-class (forget class 100). PAMI weighted_mumis.sh.
set -euo pipefail
source "$(dirname "$0")/_common.sh"

SEED=${SEED:-0}
NET=${NET:-ResNet18}
FORGET_CLASS=${FORGET_CLASS:-100}
B=${B:-256}
LR=${LR:-4e-6}
# fcp shrinks under weight=80 so δ never fires; 80 ep destroys RA. ep=2: FA=0, RA~62.6
EPOCHS=${EPOCHS:-2}
STOP_TH=${STOP_TH:-1.1}
WEIGHT=${WEIGHT:-80}

python runners/full.py --seed "$SEED" -net "$NET" -forget_class "$FORGET_CLASS" \
    -dataset TinyImagenet -method mumis -b "$B" -lr "$LR" -epochs "$EPOCHS" \
    -stop_threshold "$STOP_TH" -weight "$WEIGHT" -model_name "$NET" -norm_type fro
