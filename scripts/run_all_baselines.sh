#!/usr/bin/env bash
# Batch-run all baseline methods (full-class + sub-class settings).
set -euo pipefail
source "$(dirname "$0")/_common.sh"

SEED=${SEED:-0}
FORGET_CLASS_FULL=${FORGET_CLASS_FULL:-69}
FORGET_CLASS_SUB=${FORGET_CLASS_SUB:-71}

FORGET_CLASS="$FORGET_CLASS_FULL" SEED="$SEED" bash scripts/baselines_class.sh
FORGET_CLASS="$FORGET_CLASS_SUB" SEED="$SEED" bash scripts/baselines_subclass.sh
