#!/usr/bin/env bash
# PinsFaceRecognition full-class (forget class 100). PAMI note: lr=4e-4, RA~92.8, ep=48.
set -euo pipefail
source "$(dirname "$0")/_common.sh"

SEED=${SEED:-0}
NET=${NET:-ResNet18}
FORGET_CLASS=${FORGET_CLASS:-100}
B=${B:-256}
LR=${LR:-4e-4}
EPOCHS=${EPOCHS:-48}
STOP_TH=${STOP_TH:-3}

python runners/full.py --seed "$SEED" -net "$NET" -forget_class "$FORGET_CLASS" \
    -dataset PinsFaceRecognition -method mumis -b "$B" -lr "$LR" -epochs "$EPOCHS" \
    -stop_threshold "$STOP_TH" -model_name "$NET" -norm_type fro
