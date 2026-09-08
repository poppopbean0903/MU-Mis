# MU-Mis

Official code for **MUMis** machine unlearning, plus LoTUS / SCRUB / SalUn / SSD / MUNBa and other baselines.

Tasks: **full-class**, **sub-class**, **random-subset**, **sequential**.

Implementation follows this repo (and `MUMis_pami`). Do not expect a 1:1 match with paper appendix tables.

## Install

Do **not** `pip install -e .`: it upgrades `torchvision` past `torch 1.12`.

Verified: `torch==1.12.0+cu113`, `torchvision==0.13.0+cu113`. Then:

```bash
pip install numpy pandas tqdm Pillow scikit-learn
cd MU-Mis
export PYTHONPATH="$PWD"
```

Scripts set `PYTHONPATH` themselves. Run all commands from the repo root.

## Layout

| Path | Role |
|------|------|
| `runners/full.py` | Full-class unlearning |
| `runners/sub.py` | Sub-class unlearning (CIFAR-20) |
| `runners/randomset.py` | Random-subset unlearning |
| `runners/sequential.py` | Sequential unlearning |
| `unlearn_alg/Alg_*.py` | Method implementations |
| `unlearn_alg/method.py` | `-method` dispatch |
| `unlearn_alg/models.py` | ResNet18 / ViT / AllCNN / VGG |
| `scripts/` | Train / unlearn / eval entrypoints |
| `ckp/` | Pretrained / retrain weights (not shipped) |
| `data/` | Datasets (not shipped) |
| `outputs/*.csv` | Per-run metrics (not shipped) |
| `tmp_save/` | Unlearned weights |

`data/`, `ckp/`, `outputs/` are gitignored and are not part of this release.

## Data and checkpoints

| Path | Notes |
|------|--------|
| `data/` | CIFAR / SVHN auto-download. Tiny-ImageNet: `data/TINYIMG/processed/`. Pins: `data/pins_face_recognition/{train,val}` (ImageFolder). |
| `ckp/ResNet18-{Dataset}.pth` | Pretrained, e.g. `ResNet18-Cifar100.pth` |
| `ckp/ResNet18-{Dataset}-retrain-{seed}.pth` | Optional retrain gold standard |

If random-subset cache errors on `datasets.Cifar10`, delete the matching `.pth` under `data/MU-DATASET/` and rerun.

## Train

Pretrain on the **full** train set (forget ∪ retain). Writes `ckp/{NET}-{DATASET}.pth`.

```bash
# CIFAR-100 ResNet-18 (default)
bash scripts/train_pretrained.sh

DATASET=Cifar10 bash scripts/train_pretrained.sh
DATASET=Svhn bash scripts/train_pretrained.sh
DATASET=Cifar20 bash scripts/train_pretrained.sh
```

Retrain on the **retain** set only (gold-standard unlearning). Writes `ckp/{NET}-{DATASET}-retrain-{forget_class}-{seed}.pth`.

```bash
FORGET_CLASS=69 bash scripts/train_retrain.sh
```

Defaults: SGD `lr=0.1`, momentum 0.9, `wd=5e-4`, cosine schedule, `epochs=30`, `b=256`. ViT uses Adam. Optional `-lambda_jr` adds Jacobian regularization during pretrain.

Unlearn methods (except `pretrain` / `retrain`) **require** the pretrained checkpoint.

## Unlearn

Generic form: extra `-key value` pairs are forwarded to the method.

```bash
python runners/full.py --seed 0 -net ResNet18 -dataset Cifar100 -forget_class 69 \
  -method mumis -b 256 -lr 7e-5 -epochs 50 \
  -stop_threshold 1.45 -model_name ResNet18 -norm_type fro
```

| Runner | Task | Forget spec |
|--------|------|-------------|
| `runners/full.py` | Drop one class | `-forget_class` |
| `runners/sub.py` | Drop one CIFAR-100 class inside a CIFAR-20 superclass | `-forget_class` (CIFAR-100 id) |
| `runners/randomset.py` | Drop a random fraction of train samples | `-forget_perc` (e.g. `0.1`) |
| `runners/sequential.py` | Forget classes one after another | `-task sequential_full \| sequential_sub` |

### `-method`

| Flag | File | Notes |
|------|------|--------|
| `mumis` | `Alg_Mumis.py` | Sensitivity-gap + confusing class \(c'\); stop when fcp gap \(<\delta\) |
| `lotus` | `Alg_Lotus.py` | `-alpha` `-subset_size` `-prob_transformer` `-stop_threshold` |
| `munba` | `Alg_MUNBa.py` | |
| `scrub` | `Alg_Scrub.py` | `-alpha` `-gamma` `-msteps` `-temperature` |
| `salun` | `Alg_Salun.py` | `-salun_th` |
| `ssd` | `Alg_SSD.py` | `-dampening_constant` `-selection_weighting` |
| `badteacher` | `Alg_BT.py` | `-temperature` |
| `jit` | `Alg_Jit.py` | |
| `duck` | `Alg_Duck.py` | |
| `finetune` | `method.py` | Fine-tune on retain |
| `retrain` | `method.py` | Train from scratch on retain |
| `pretrain` | `method.py` | Train from scratch on full data |
| `NegativeGradient` | `method.py` | `-target_accuracy` `-mode CR` |
| `RandomLabels` | `method.py` | `-target_accuracy` `-mode CR` |
| `cfk` / `euk` | `method.py` | Continual / exact unlearning variants |
| `scar` | `method.py` | Needs surrogate (`-method scar`) |

### MUMis scripts (seed=0 HPs)

```bash
bash scripts/mumis_class.sh              # CIFAR-100 class 69
bash scripts/mumis_subclass_all.sh       # Lamp 40 / Rocket 69 / Sea 71
bash scripts/mumis_random.sh             # CIFAR-10 10%, confuse_k=+1
DATASET=Svhn bash scripts/mumis_random.sh
bash scripts/mumis_pins.sh               # PinsFace class 100
bash scripts/mumis_tiny.sh               # Tiny-ImageNet class 100
bash scripts/mumis_sequential.sh         # sequential_full CIFAR-100 0–4
TASK=sequential_sub bash scripts/mumis_sequential.sh
```

Random-subset \(c'\): default `confuse_k=1` i.e. \(c'=(y+1)\bmod n\). Override with `CONFUSE_K=-1` or `random`. `scripts/mumis_random_fixk.sh` runs both \(k=\pm 1\).

MUMis knobs: `-lr` `-epochs` `-stop_threshold` (\(\delta\)) `-norm_type` (`fro`) `-weight` `-confuse_k` `-model_name`.

### Baselines

```bash
bash scripts/run_all_baselines.sh          # CIFAR-100-69 + CIFAR-20-71
bash scripts/run_lotus_example.sh          # LoTUS α sweep on CIFAR-100-69
```

## Metrics

Each run appends a row to `outputs/*.csv`. Main-table mapping:

- **class / subclass**: RA = `RetainValidAcc`, FA = `ForgetValidAcc`, TA = `TestAcc`
- **random subset**: RA = `RetainTrainAcc`, FA = `ForgetTrainAcc`, TA = `TestAcc`

CSV `MIA` is the fast entropy attack used inside the runner, not the full MIA suite.

### Seed=0 vs paper (ResNet-18)

| Experiment | Script HPs | This repo | Paper |
|------------|------------|-----------|-------|
| CIFAR-100-69 | `7e-5 / δ=1.45 / ep=50 / b=256` | 76.35 / 0.00 / 75.71 | 76.42 / 0.00 / 75.64 |
| Lamp-40 | `5e-5 / δ=2 / ep=40` | 84.20 / 11.0 / 83.42 | 84.36 / 11.70 / 83.66 |
| Rocket-69 | `3e-5 / δ=3 / ep=40` | 84.02 / 3.0 / 83.34 | 84.28 / 2.91 / 83.50 |
| Sea-71 | `1e-4 / δ=0.9 / ep=50` | 84.21 / 80.0 / 84.15 | 84.35 / 81.00 / 84.33 |
| Random CIFAR-10 10% | `k=1, w=0.27, 3e-5, δ=4, b=1024` | 98.06 / 98.14 / 91.24 | 97.76 / 97.43 / 91.50 |
| Random SVHN 10% | `k=1, w=0.5, 3e-5, δ=3, ep=20` | 96.33 / 96.45 / 92.88 | 95.48 / 95.50 / 94.22 |
| Pins-100 | `4e-4 / δ=3 / ep=48` | 92.78 / 0.0 / 91.56 | — |
| Tiny-100 | `4e-6, w=80, ep=2` | 62.65 / 0.0 / 62.32 | — |

On SVHN, `k=+1` over-forgets vs the paper (PAMI uses random \(c'\)). `w=0.5/δ=3` is stable; paper `1e-4/δ=4` with `k=1` collapses.

On Tiny, `weight=80` shrinks fcp so \(\delta\) never fires; default `ep=2` (more epochs hurt RA).

## Extra eval

```bash
# Entropy / SCRUB-loss / optional LiRA. Needs ckp/mia_eval/{pretrain,retrain,mumis}/
bash scripts/eval_mia.sh                  # seed=0, all models, all settings
bash scripts/eval_mia.sh 0 mumis full true

# KL(retrain || unlearn), paper Eq. A4
python eval_kl.py -net ResNet18 -dataset Cifar100 \
  -unlearn_ckpt tmp_save/utility/full/ResNet18-Cifar100-69/mumis.pt \
  -retrain_ckpt ckp/ResNet18-Cifar100-retrain-69.pth
```
