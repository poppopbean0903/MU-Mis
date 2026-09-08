#!/usr/bin/env bash
# Run representative baselines for class-wise unlearning (CIFAR-100 / ResNet18).
# Hyper-parameters follow each baseline's original paper; adjust to your setting.
set -euo pipefail
source "$(dirname "$0")/_common.sh"

SEED=${SEED:-0}
NET=ResNet18
DATASET=Cifar100
FORGET_CLASS=${FORGET_CLASS:-69}
B=256

# Finetune on retain set
python runners/full.py --seed $SEED -net $NET -forget_class $FORGET_CLASS -dataset $DATASET \
    -method finetune -b $B -lr 1e-2 -epochs 10 -model_name $NET

# NegativeGradient
python runners/full.py --seed $SEED -net $NET -forget_class $FORGET_CLASS -dataset $DATASET \
    -method NegativeGradient -b $B -lr 1e-3 -epochs 10 -model_name $NET \
    -wd_unlearn 5e-4 -target_accuracy 0.01 -mode CR

# RandomLabels
python runners/full.py --seed $SEED -net $NET -forget_class $FORGET_CLASS -dataset $DATASET \
    -method RandomLabels -b $B -lr 1e-3 -epochs 10 -model_name $NET \
    -wd_unlearn 5e-4 -target_accuracy 0.01 -mode CR

# BadTeacher
python runners/full.py --seed $SEED -net $NET -forget_class $FORGET_CLASS -dataset $DATASET \
    -method badteacher -b $B -lr 1e-3 -epochs 3 -model_name $NET -temperature 1

# SCRUB
python runners/full.py --seed $SEED -net $NET -forget_class $FORGET_CLASS -dataset $DATASET \
    -method scrub -b $B -lr 5e-4 -epochs 5 -model_name $NET \
    -wd 5e-4 -alpha 0.5 -gamma 0.99 -msteps 3 -temperature 1

# SalUn
python runners/full.py --seed $SEED -net $NET -forget_class $FORGET_CLASS -dataset $DATASET \
    -method salun -b $B -lr 1e-2 -epochs 5 -model_name $NET -salun_th 0.6

# SSD
python runners/full.py --seed $SEED -net $NET -forget_class $FORGET_CLASS -dataset $DATASET \
    -method ssd -b $B -lr 1e-3 -epochs 1 -model_name $NET \
    -dampening_constant 1 -selection_weighting 50

# LoTUS
python runners/full.py --seed $SEED -net $NET -forget_class $FORGET_CLASS -dataset $DATASET \
    -method lotus -b $B -lr 1e-3 -epochs 5 -model_name $NET \
    -alpha 4 -subset_size 0.3 -weight_decay 5e-4 -prob_transformer gumbel-softmax -stop_threshold 0.5

# MUNBa
python runners/full.py --seed $SEED -net $NET -forget_class $FORGET_CLASS -dataset $DATASET \
    -method munba -b $B -lr 1e-3 -epochs 5 -model_name $NET
