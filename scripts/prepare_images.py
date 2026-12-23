"""Decode a DG dataset into one uint8 tensor for end-to-end fine-tuning (data/<dataset>_images.pt).

PACS (~1.5 GB) uses exactly the same train/val split as the cached-feature experiments (read from the
feature cache if present, otherwise recomputed with the same seed). Other datasets (Office-Home,
~2.4 GB) get the same 80/20 per-domain, per-class stratified split with seed 0. Images are resized to
227x227 (DomainBed also resizes to a fixed square for evaluation).

    python scripts/prepare_images.py                        # PACS
    python scripts/prepare_images.py --dataset officehome
"""
import argparse
import io
import os
import sys

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from prepare_pacs import load_parquet, stratified_split  # noqa: E402
from tgp.data import DATASETS  # noqa: E402

SIZE = 227  # native PACS resolution


def load_hf_parquets(repo, data_dir, name):
    """Download every parquet shard of a Hugging Face dataset and concatenate them in file order."""
    import pandas as pd
    from huggingface_hub import HfApi, hf_hub_download
    files = sorted(f.rfilename for f in HfApi().dataset_info(repo).siblings if f.rfilename.endswith(".parquet"))
    paths = [hf_hub_download(repo, f, repo_type="dataset", local_dir=os.path.join(data_dir, f"raw_{name}"))
             for f in files]
    return pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(DATASETS), default="pacs")
    ap.add_argument("--data_dir", default=os.path.join(ROOT, "data"))
    ap.add_argument("--val_frac", type=float, default=0.2)
    ap.add_argument("--split_seed", type=int, default=0)
    args = ap.parse_args()

    ds = DATASETS[args.dataset]
    DOMAINS = ds["domains"]
    df = load_parquet(args.data_dir) if args.dataset == "pacs" else load_hf_parquets(ds["hf"], args.data_dir, args.dataset)
    names = df["domain"].astype(str).str.lower().str.replace(" ", "_").values
    domains = np.array([DOMAINS.index(d) for d in names])
    labels = df["label"].values.astype(np.int64)

    feats = os.path.join(args.data_dir, "pacs_resnet18_feats.pt")
    if args.dataset == "pacs" and os.path.exists(feats):
        is_val = torch.load(feats)["is_val"].numpy()
        print("using train/val split from", feats)
    else:
        is_val = stratified_split(labels, domains, args.val_frac, args.split_seed)

    images = torch.empty(len(df), 3, SIZE, SIZE, dtype=torch.uint8)
    for i, cell in enumerate(tqdm(df["image"].values, desc="decode")):
        im = Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
        if im.size != (SIZE, SIZE):
            im = im.resize((SIZE, SIZE), Image.BILINEAR)
        images[i] = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)

    out = os.path.join(args.data_dir, f"{args.dataset}_images.pt")
    torch.save({"images": images, "labels": torch.from_numpy(labels), "domains": torch.from_numpy(domains),
                "is_val": torch.from_numpy(is_val), "domain_names": DOMAINS}, out)
    print("saved", out, tuple(images.shape))


if __name__ == "__main__":
    main()
