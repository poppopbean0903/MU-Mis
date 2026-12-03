# MU-Mis

Official PyTorch implementation of **MU-Mis** (Machine Unlearning by Minimizing Input Sensitivity).

**Paper:** [Remaining-data-free Machine Unlearning by Suppressing Sample Contribution](https://proceedings.iclr.cc/paper_files/paper/2026/hash/2e520272aa448c0b8662d13e878dd717-Abstract-Conference.html) (ICLR 2026)

MU-Mis suppresses a forget sample's contribution by reducing the input-sensitivity gap between its target-class logit and a competing-class logit. Model updates use the pretrained model and forget set; the runners also construct retain splits to report evaluation metrics.

## Setup

Python 3.8+ and a CUDA-capable GPU are required by the training runners. From the repository root:

```bash
pip install -r requirements.txt
mkdir -p data
```

CIFAR datasets are downloaded automatically. For Tiny-ImageNet and Pins Face Recognition, prepare the data in the layout expected by [unlearn_alg/datasets.py](unlearn_alg/datasets.py).

## Run MU-Mis

First train a model (or place an existing checkpoint at `ckp/<NET>-<DATASET>.pth`). The default command trains ResNet-18 on CIFAR-100:

```bash
bash scripts/train_pretrained.sh
bash scripts/mumis_class.sh
```

The experiment scripts cover these settings:

| Setting | Script | Default |
| --- | --- | --- |
| Class | [mumis_class.sh](scripts/mumis_class.sh) | CIFAR-100, forget class 69 |
| Subclass | [mumis_subclass.sh](scripts/mumis_subclass.sh) | CIFAR-20, forget subclass 71 |
| Random subset | [mumis_random.sh](scripts/mumis_random.sh) | CIFAR-10, forget 10% |
| Sequential | [mumis_sequential.sh](scripts/mumis_sequential.sh) | CIFAR-100, classes 0–4 |
| Other datasets | [mumis_tiny.sh](scripts/mumis_tiny.sh), [mumis_pins.sh](scripts/mumis_pins.sh) | Tiny-ImageNet, Pins Face Recognition |

Use a checkpoint trained on the **same dataset and network** as the unlearning run. For example, before the random-subset script, run `DATASET=Cifar10 bash scripts/train_pretrained.sh`. Scripts accept environment overrides such as `SEED`, `NET`, `DATASET`, and `FORGET_CLASS` or `FORGET_PERC`.

## Code and outputs

- [unlearn_alg/Alg_Mumis.py](unlearn_alg/Alg_Mumis.py): MU-Mis loss, competing-class selection, and stopping rule; [unlearn_alg/method.py](unlearn_alg/method.py): method dispatch and baselines.
- [runners/](runners/): class, subclass, random-subset, and sequential experiments; [scripts/](scripts/): runnable presets, pretraining, retraining, and baselines.
- [eval_kl.py](eval_kl.py): KL divergence against a retrained checkpoint; [scripts/eval_mia.sh](scripts/eval_mia.sh): MIA comparison (requires checkpoints under `ckp/mia_eval/`).

Runs save model weights in `tmp_save/utility/`, metrics in `outputs/*.csv`, and reusable data splits in `data/MU-DATASET/`.
