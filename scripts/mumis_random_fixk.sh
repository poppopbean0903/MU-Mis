#!/usr/bin/env bash
# MUMIS random-subset with fixed confusing-class offsets (k=-1 and k=+1).
# Uses dataset HPs from mumis_random.sh; only overrides CONFUSE_K.
set -euo pipefail
source "$(dirname "$0")/_common.sh"

SEED=${SEED:-0}
NET=${NET:-ResNet18}
DATASET=${DATASET:-Cifar10}
FORGET_PERC=${FORGET_PERC:-0.1}

for CONFUSE_K in -1 1; do
  echo "=== MUMIS random subset | confuse_k=$CONFUSE_K ==="
  CONFUSE_K="$CONFUSE_K" SEED="$SEED" NET="$NET" DATASET="$DATASET" \
    FORGET_PERC="$FORGET_PERC" bash scripts/mumis_random.sh
done
