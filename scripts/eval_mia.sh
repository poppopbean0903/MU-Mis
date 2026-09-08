#!/usr/bin/env bash
# Comprehensive MIA evaluation: Entropy / SCRUB-loss / (Offline) LiRA.
# Expects pre-saved checkpoints under `ckp/mia_eval/{pretrain,retrain,mumis}/`.
set -euo pipefail
source "$(dirname "$0")/_common.sh"

SEED=${1:-0}
MODELS=${2:-all}            # all | "retrain,mumis" | ...
EXPERIMENT=${3:-all}        # full | sub | random | all
INCLUDE_LIRA=${4:-false}

LIRA_FLAG=""
[[ "$INCLUDE_LIRA" == "true" ]] && LIRA_FLAG="--include_lira"

mkdir -p results
python eval_mia_comparison.py \
    --seed $SEED \
    --models "$MODELS" \
    --experiment $EXPERIMENT \
    --output results/mia_comparison_seed${SEED}.md \
    $LIRA_FLAG
