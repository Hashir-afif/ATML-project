"""Frozen rankings and cross-batch negatives for the matched PACS ablation."""
import hashlib

import torch

DINO = "facebook/dinov2-base"
REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"
CACHE = "data/pacs_dino.pt"


def image_hash(images):
    return hashlib.sha256(memoryview(images.contiguous().numpy())).hexdigest()


def load_dino(path, bank):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    features = blob["features"]
    if (blob["model"] != DINO or blob["revision"] != REVISION
            or blob["images_sha256"] != image_hash(bank.images)
            or not torch.equal(blob["labels"], bank.labels.cpu())
            or not torch.equal(blob["domains"], bank.domains)
            or features.shape != (len(bank.images), 768)
            or features.dtype != torch.float32
            or not torch.allclose(features.norm(dim=1), torch.ones(len(features)), atol=1e-5)):
        raise ValueError("DINO cache does not match the PACS bank or pinned model")
    return features.to(bank.device)


class NegativeQueue:
    """FIFO of detached classification features, including all three source roles."""
    def __init__(self, capacity):
        self.capacity = capacity
        self.entries = None

    @torch.no_grad()
    def push(self, features, labels, domains):
        items = (features.detach(), labels, domains)
        if self.entries is not None:
            items = tuple(torch.cat((prev, now)) for prev, now in zip(self.entries, items))
        self.entries = tuple(item[-self.capacity:] for item in items)

    def pool(self, features, labels, judge):
        if self.entries is None:
            return features, labels
        old, y, domains = self.entries
        keep = domains != judge
        return torch.cat((features, old[keep])), torch.cat((labels, y[keep]))


def diagnostics(model, loss_cls, weighted_loss, labels, pairs):
    """Mean other-class count over symmetric endpoints and adapter gradient ratio."""
    params = tuple(model.adapter.parameters())

    def norm(loss):
        grads = torch.autograd.grad(loss, params, retain_graph=True)
        return sum(g.square().sum() for g in grads).sqrt()

    if not len(pairs):
        return dict(negatives=0., adapter_ratio=0.)
    counts = (labels[pairs.flatten(), None] != labels[None, :]).sum(1)
    ratio = norm(weighted_loss) / norm(loss_cls).clamp_min(1e-12)
    return dict(negatives=counts.float().mean().item(), adapter_ratio=ratio.item())
