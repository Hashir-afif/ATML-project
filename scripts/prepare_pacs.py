"""Download PACS and cache frozen ImageNet ResNet-18 features.

The backbone is frozen (proposal: "begin with a frozen backbone"), so we run it
once and store 512-d pooled features:
  * `clean`: one center-crop view per image (used for validation / test)
  * `aug`:   V augmented views per image (sampled during training)

Each domain is split 80/20 into train / val with a fixed seed (stratified by
class). The val split of the *source* domains is the only data used for model
and hyperparameter selection; the target domain is used only for reporting.

Usage:
    python scripts/prepare_pacs.py --views 10
"""
import argparse
import io
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import models, transforms
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tgp.data import DOMAINS  # noqa: E402

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

CLEAN_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
# DomainBed-style training augmentation.
AUG_TF = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.3, 0.3, 0.3, 0.3),
    transforms.RandomGrayscale(p=0.1),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def load_parquet(data_dir):
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("flwrlabs/pacs", "data/train-00000-of-00001.parquet",
                           repo_type="dataset", local_dir=os.path.join(data_dir, "raw"))
    return pd.read_parquet(path)


def decode(cell):
    raw = cell["bytes"] if isinstance(cell, dict) else cell
    return Image.open(io.BytesIO(raw)).convert("RGB")


def stratified_split(labels, domains, val_frac, seed):
    rng = np.random.RandomState(seed)
    is_val = np.zeros(len(labels), dtype=bool)
    for d in np.unique(domains):
        for c in np.unique(labels):
            idx = np.where((domains == d) & (labels == c))[0]
            rng.shuffle(idx)
            is_val[idx[: int(round(val_frac * len(idx)))]] = True
    return is_val


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=os.path.join(ROOT, "data"))
    ap.add_argument("--views", type=int, default=10)
    ap.add_argument("--val_frac", type=float, default=0.2)
    ap.add_argument("--split_seed", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=128)
    args = ap.parse_args()

    df = load_parquet(args.data_dir)
    print("columns:", list(df.columns), "rows:", len(df))
    domain_col = "domain"
    label_col = "label"
    dom_names = df[domain_col].astype(str).str.lower().str.replace(" ", "_").values
    domains = np.array([DOMAINS.index(d) for d in dom_names])
    labels = df[label_col].values.astype(np.int64)
    is_val = stratified_split(labels, domains, args.val_frac, args.split_seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    net.eval().to(device)

    images = [decode(c) for c in tqdm(df["image"].values, desc="decode")]
    n = len(images)
    clean = torch.zeros(n, 512, dtype=torch.float16)
    aug = torch.zeros(n, args.views, 512, dtype=torch.float16)

    def run(tf, out_fn, desc):
        for s in tqdm(range(0, n, args.batch_size), desc=desc):
            batch = torch.stack([tf(im) for im in images[s:s + args.batch_size]]).to(device)
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                f = net(batch)
            out_fn(s, f.float().cpu().half())

    run(CLEAN_TF, lambda s, f: clean.__setitem__(slice(s, s + len(f)), f), "clean")
    for v in range(args.views):
        run(AUG_TF, lambda s, f: aug.__setitem__((slice(s, s + len(f)), v), f), f"aug view {v}")

    out = os.path.join(args.data_dir, "pacs_resnet18_feats.pt")
    torch.save({
        "clean": clean, "aug": aug,
        "labels": torch.from_numpy(labels), "domains": torch.from_numpy(domains),
        "is_val": torch.from_numpy(is_val), "domain_names": DOMAINS,
    }, out)
    for d, name in enumerate(DOMAINS):
        m = domains == d
        print(f"{name:13s} n={m.sum():5d} train={(m & ~is_val).sum():5d} val={(m & is_val).sum():4d}")
    print("saved", out)


if __name__ == "__main__":
    main()
