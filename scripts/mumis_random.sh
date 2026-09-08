#!/usr/bin/env bash
# MUMIS -- random-subset unlearning.
# Paper: c' is fixed (k=+1 or k=-1). Default k=+1 i.e. c'=(y+1)%n.
# Override: CONFUSE_K=-1 or CONFUSE_K=random.
# Dataset-specific HPs from seed-0 runs in this repo (see README).
set -euo pipefail
source "$(dirname "$0")/_common.sh"

SEED=${SEED:-0}
NET=${NET:-ResNet18}
DATASET=${DATASET:-Cifar10}
FORGET_PERC=${FORGET_PERC:-0.1}
CONFUSE_K=${CONFUSE_K:-1}
NORM=${NORM:-fro}

if [ "$DATASET" = "Svhn" ]; then
  # k=+1: w=0.27/stop=4 collapses; w=0.5/stop=3 is stable (RA/FA/TA ~96.33/96.45/92.88 vs paper 95.48/95.50/94.22)
  B=${B:-1024}
  LR=${LR:-3e-5}
  EPOCHS=${EPOCHS:-20}
  STOP_TH=${STOP_TH:-3}
  WEIGHT=${WEIGHT:-0.5}
else
  # Cifar10 10%: RA/FA/TA ~98.06/98.14/91.24 (paper 97.76/97.43/91.50)
  B=${B:-1024}
  LR=${LR:-3e-5}
  EPOCHS=${EPOCHS:-48}
  STOP_TH=${STOP_TH:-4}
  WEIGHT=${WEIGHT:-0.27}
fi

python runners/randomset.py --seed "$SEED" -net "$NET" -forget_perc "$FORGET_PERC" -dataset "$DATASET" \
    -method mumis -b "$B" -lr "$LR" -epochs "$EPOCHS" \
    -stop_threshold "$STOP_TH" -model_name "$NET" -norm_type "$NORM" \
    -confuse_k "$CONFUSE_K" -weight "$WEIGHT"
