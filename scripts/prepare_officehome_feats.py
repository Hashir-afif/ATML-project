"""Frozen ImageNet ResNet-18 features for Office-Home, in the same format as the PACS features.

    python scripts/prepare_images.py --dataset officehome      # first: download, 227 x 227 images, 80/20 split
    python scripts/prepare_officehome_feats.py                 # then this: data/officehome_resnet18_feats.pt

Same network, transforms and number of augmented views as scripts/prepare_pacs.py (PACS images are 227 x 227 too). The random crops
are seeded per image, but library versions still change them slightly, so ALL runs of one experiment must share one file.
"""
import argparse
import os
import sys
import time

import torch
from PIL import Image
from torchvision import models

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from prepare_pacs import AUG_TF, CLEAN_TF  # noqa: E402


class Views(torch.utils.data.Dataset):
    """Item i: the clean view of image i followed by its augmented views."""

    def __init__(self, path, views, index):
        self.path, self.views, self.index, self.images = path, views, index, None

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        if self.images is None:  # opened once per worker, without copying the file into memory
            self.images = torch.load(self.path, mmap=True)["images"]
        i = int(self.index[k])
        im = Image.fromarray(self.images[i].permute(1, 2, 0).numpy())
        torch.manual_seed(i)
        return torch.stack([CLEAN_TF(im)] + [AUG_TF(im) for _ in range(self.views)])


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=os.path.join(ROOT, "data", "officehome_images.pt"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "officehome_resnet18_feats.pt"))
    ap.add_argument("--views", type=int, default=10)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=0, help="TEST ONLY: use this many evenly spaced images")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    blob = torch.load(a.images, mmap=True)
    n = len(blob["labels"])
    index = torch.arange(n) if not a.limit else torch.linspace(0, n - 1, a.limit).long()
    net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    net.eval().to(a.device)
    feats, t = torch.zeros(len(index), a.views + 1, 512, dtype=torch.float16), time.time()
    loader = torch.utils.data.DataLoader(Views(a.images, a.views, index), batch_size=32, num_workers=a.workers)
    s = 0
    for x in loader:
        with torch.autocast(a.device, dtype=torch.float16, enabled=a.device == "cuda"):
            f = net(x.flatten(0, 1).to(a.device))
        feats[s:s + len(x)] = f.float().view(len(x), a.views + 1, 512).cpu().half()
        s += len(x)
        if s // 32 % 50 == 0 or s == len(index):
            print(f"{s}/{len(index)} images, {(time.time() - t) / 60:.1f} min", flush=True)
    assert torch.isfinite(feats).all() and (feats.abs().sum(-1) > 0).all(), "empty or broken features"
    tmp = a.out + ".tmp"
    torch.save({"clean": feats[:, 0].clone(), "aug": feats[:, 1:].clone(), "labels": blob["labels"][index].clone(),
                "domains": blob["domains"][index].clone(), "is_val": blob["is_val"][index].clone(), "domain_names": blob["domain_names"]}, tmp)
    os.replace(tmp, a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
