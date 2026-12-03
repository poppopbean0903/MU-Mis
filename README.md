# MU-Mis

Official implementation of **MU-Mis** (Machine Unlearning by Minimizing Input Sensitivity). It suppresses the contribution of data to be forgotten using only the pretrained model and forget set, without access to the remaining training data.

**Paper:** [Remaining-data-free Machine Unlearning by Suppressing Sample Contribution](https://proceedings.iclr.cc/paper_files/paper/2026/hash/2e520272aa448c0b8662d13e878dd717-Abstract-Conference.html) (ICLR 2026)

## Quick start

Requires Python 3.8+ and a CUDA-capable GPU.

```bash
pip install -r requirements.txt
bash scripts/train_pretrained.sh  # creates ckp/ResNet18-Cifar100.pth
bash scripts/mumis_class.sh       # class unlearning on CIFAR-100
```

Other experiment presets are in [`scripts/`](scripts/); the MU-Mis implementation is in [`unlearn_alg/Alg_Mumis.py`](unlearn_alg/Alg_Mumis.py).
