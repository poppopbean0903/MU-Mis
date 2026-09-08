#!/usr/bin/env bash
# Sequential unlearning. HPs from MUMis_pami sequential_full_mumis.sh /
# re-seq_sub_mumis.sh (not paper appendix tables).
set -euo pipefail
source "$(dirname "$0")/_common.sh"

SEED=${SEED:-0}
NET=${NET:-ResNet18}
TASK=${TASK:-sequential_full}   # sequential_full | sequential_sub

if [ "$TASK" = "sequential_full" ]; then
    DATASET=${DATASET:-Cifar100}
    B=${B:-64}
    EPOCHS=${EPOCHS:-80}
    CLASSES=(0 1 2 3 4)
    LRS=(2e-4 1e-4 1e-4 1e-4 1e-4)
    STS=(2 1.6 1.6 2.3 1.9)
    for i in "${!CLASSES[@]}"; do
        python runners/sequential.py --seed "$SEED" -net "$NET" -forget_class "${CLASSES[$i]}" \
            -dataset "$DATASET" -method mumis -b "$B" -lr "${LRS[$i]}" -epochs "$EPOCHS" \
            -stop_threshold "${STS[$i]}" -task "$TASK" -model_name "$NET" -decay 5
    done
else
    DATASET=${DATASET:-Cifar20}
    B=${B:-256}
    CLASSES=(54 62 70 82 92)
    LRS=(5e-6 1e-6 1e-7 1e-6 3e-6)
    STS=(1.4 1.4 0.95 2 10)
    EPS=(30 30 30 7 9)
    for i in "${!CLASSES[@]}"; do
        python runners/sequential.py --seed "$SEED" -net "$NET" -forget_class "${CLASSES[$i]}" \
            -dataset "$DATASET" -method mumis -b "$B" -lr "${LRS[$i]}" -epochs "${EPS[$i]}" \
            -stop_threshold "${STS[$i]}" -task "$TASK" -model_name "$NET" -weight 80
    done
fi
