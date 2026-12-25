"""Image-level PACS data for end-to-end fine-tuning.

ImageBank has the same interface as FeatureBank (sample / eval_set / train_idx / sources / target),
but returns augmented image batches. Images stay in CPU memory as uint8; each batch is moved to the
GPU and augmented there (random resized crop, flip, colour jitter, grayscale -- the same recipe as the
cached-feature views), so the CPU never becomes the bottleneck on Kaggle.
"""
import torch
import torch.nn.functional as F
from torchvision.ops import roi_align

from .data import DOMAINS

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
OUT = 224


def normalize(x):
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def center(x_uint8):
    """Evaluation view: resize to 224, normalise."""
    x = x_uint8.float() / 255
    return normalize(F.interpolate(x, size=(OUT, OUT), mode="bilinear", align_corners=False))


def augment(x_uint8, gen):
    """Per-sample random augmentation on GPU. x_uint8: [N, 3, H, W] uint8 on the target device."""
    n, _, h, w = x_uint8.shape
    dev = x_uint8.device
    x = x_uint8.float() / 255

    def rand(*shape):
        return torch.rand(*shape, generator=gen, device=dev)

    # RandomResizedCrop(scale=(0.7, 1.0), ratio=(3/4, 4/3)) via roi_align
    area = (0.7 + 0.3 * rand(n)) * h * w
    logr = torch.log(torch.tensor(3 / 4, device=dev)) + rand(n) * torch.log(torch.tensor(16 / 9, device=dev))
    ratio = torch.exp(logr)
    cw = torch.sqrt(area * ratio).clamp(max=w)
    ch = torch.sqrt(area / ratio).clamp(max=h)
    x0 = rand(n) * (w - cw)
    y0 = rand(n) * (h - ch)
    boxes = torch.stack([torch.arange(n, device=dev, dtype=torch.float), x0, y0, x0 + cw, y0 + ch], 1)
    x = roi_align(x, boxes, output_size=(OUT, OUT), aligned=True)

    # horizontal flip, p = 0.5
    flip = rand(n) < 0.5
    x = torch.where(flip.view(n, 1, 1, 1), x.flip(3), x)

    # colour jitter (brightness, contrast, saturation 0.3; hue approximated by channel mixing)
    def f(s):
        return (1 + (2 * rand(n) - 1) * s).view(n, 1, 1, 1)

    x = x * f(0.3)
    gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    x = (x - gray.mean((2, 3), keepdim=True)) * f(0.3) + gray.mean((2, 3), keepdim=True)
    gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    x = (x - gray) * f(0.3) + gray
    hue = 0.1 * (2 * rand(n, 3, 3) - 1) + torch.eye(3, device=dev)
    x = torch.einsum("nij,njhw->nihw", hue / hue.sum(2, keepdim=True), x)

    # random grayscale, p = 0.1
    gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1).expand(-1, 3, -1, -1)
    x = torch.where((rand(n) < 0.1).view(n, 1, 1, 1), gray, x)
    return normalize(x.clamp(0, 1))


class ImageBank:
    def __init__(self, path, target, device):
        blob = torch.load(path)
        self.device = device
        names = list(blob.get("domain_names", DOMAINS))
        self.target = names.index(target)
        self.sources = [d for d in range(len(names)) if d != self.target]
        self.images = blob["images"]  # CPU uint8
        if torch.cuda.is_available():
            self.images = self.images.pin_memory()
        self.labels = blob["labels"].to(device)
        domains, is_val = blob["domains"], blob["is_val"]
        self.domains = domains
        self.train_idx = {d: torch.where((domains == d) & ~is_val)[0].to(device) for d in self.sources}
        self.val_idx = torch.where(torch.isin(domains, torch.tensor(self.sources)) & is_val)[0].to(device)
        self.test_idx = torch.where(domains == self.target)[0].to(device)

    def _fetch(self, idx):
        return self.images[idx.cpu()].to(self.device, non_blocking=True)

    def sample(self, domain, n, gen, exclude=None, pool=None):
        pool = self.train_idx[domain] if pool is None else pool
        if exclude is not None:
            pool = pool[~torch.isin(pool, exclude)]
        idx = pool[torch.randint(len(pool), (n,), generator=gen, device=self.device)]
        return idx, augment(self._fetch(idx), gen), self.labels[idx]

    def eval_batches(self, which, bs=256):
        idx = self.val_idx if which == "val" else self.test_idx
        for s in range(0, len(idx), bs):
            j = idx[s:s + bs]
            yield center(self._fetch(j)), self.labels[j]
