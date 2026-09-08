"""KL(retrain || unlearn) over train+val, paper Eq. A4."""
import argparse
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from unlearn_alg import datasets, models
from unlearn_alg.utils import torch_load

parser = argparse.ArgumentParser()
parser.add_argument("-net", type=str, required=True)
parser.add_argument("-dataset", type=str, required=True)
parser.add_argument("-unlearn_ckpt", type=str, required=True)
parser.add_argument("-retrain_ckpt", type=str, required=True)
parser.add_argument("-b", type=int, default=256)
args = parser.parse_args()

img_size = 32
if args.dataset.startswith("Cifar"):
    classes = int(args.dataset[5:])
elif args.dataset == "PinsFaceRecognition":
    classes, img_size = 105, 64
elif args.dataset == "TinyImagenet":
    classes, img_size = 200, 64
elif args.dataset == "Svhn":
    classes = 10
if args.net == "ViT":
    img_size = 224

data_root = "data/pins_face_recognition" if args.dataset == "PinsFaceRecognition" else "data/"
trainset = getattr(datasets, args.dataset)(root=data_root, download=True, train=True, unlearning=True, img_size=img_size)
valset = getattr(datasets, args.dataset)(root=data_root, download=True, train=False, unlearning=True, img_size=img_size)
train_dl = DataLoader(trainset, batch_size=args.b, shuffle=False)
val_dl = DataLoader(valset, batch_size=args.b, shuffle=False)

device = "cuda" if torch.cuda.is_available() else "cpu"
net = getattr(models, args.net)(num_classes=classes).to(device)
retrain = getattr(models, args.net)(num_classes=classes).to(device)
net.load_state_dict(torch_load(args.unlearn_ckpt, map_location=device))
retrain.load_state_dict(torch_load(args.retrain_ckpt, map_location=device))
net.eval()
retrain.eval()


def kl_loader(dl):
    total, n = 0.0, 0
    with torch.no_grad():
        for images, _, _ in tqdm(dl):
            images = images.to(device)
            log_u = F.log_softmax(net(images), dim=-1)
            p_r = F.softmax(retrain(images), dim=-1)
            total += F.kl_div(log_u, p_r, reduction="sum").item()
            n += images.size(0)
    return total / n

print("train_kl", kl_loader(train_dl))
print("val_kl", kl_loader(val_dl))
