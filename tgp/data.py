"""Cached-feature data (PACS, Office-Home) with per-domain sampling and rotating domain roles."""
import torch

DATASETS = {
    "pacs": {"hf": "flwrlabs/pacs", "classes": 7,
             "domains": ["art_painting", "cartoon", "photo", "sketch"]},
    "officehome": {"hf": "flwrlabs/office-home", "classes": 65,
                   "domains": ["art", "clipart", "product", "real_world"]},
}
DOMAINS = DATASETS["pacs"]["domains"]
NUM_CLASSES = DATASETS["pacs"]["classes"]


class FeatureBank:
    """Holds cached backbone features on `device` and serves domain batches."""

    def __init__(self, path, target, device, dataset="pacs"):
        blob = torch.load(path)
        names = DATASETS[dataset]["domains"]
        if list(blob.get("domain_names", names)) != names:
            raise ValueError(f"{path} does not hold {dataset} features")
        self.device = device
        self.target = names.index(target)
        self.sources = [d for d in range(len(names)) if d != self.target]
        self.clean = blob["clean"].float().to(device)
        self.aug = blob["aug"].float().to(device)
        self.labels = blob["labels"].to(device)
        domains, is_val = blob["domains"], blob["is_val"]
        self.num_views = self.aug.shape[1]
        self.domains = domains

        self.train_idx = {d: torch.where((domains == d) & ~is_val)[0].to(device) for d in self.sources}
        self.val_idx = torch.where(torch.isin(domains, torch.tensor(self.sources)) & is_val)[0].to(device)
        self.test_idx = torch.where(domains == self.target)[0].to(device)

    def sample(self, domain, n, gen, exclude=None, pool=None):
        """Random training batch of `n` items from `domain`, each with a random augmented view."""
        pool = self.train_idx[domain] if pool is None else pool
        if exclude is not None:
            pool = pool[~torch.isin(pool, exclude)]
        idx = pool[torch.randint(len(pool), (n,), generator=gen, device=self.device)]
        views = torch.randint(self.num_views, (n,), generator=gen, device=self.device)
        return idx, self.aug[idx, views], self.labels[idx]

    def eval_set(self, which):
        idx = self.val_idx if which == "val" else self.test_idx
        return self.clean[idx], self.labels[idx]


def add_shortcut(bank, keep, seed=54321):
    """Tie classes to domains: class k has home domain sources[k % 3]; elsewhere only a `keep` fraction stays.

    Applied to source train AND source val, so selection never sees balanced data. The kept images are nested
    (keep=0.05 is a subset of keep=0.1) and identical for every method and seed. The target is untouched.
    """
    n = len(bank.labels)
    luck = torch.rand(n, generator=torch.Generator().manual_seed(seed)).to(bank.labels.device)
    home = torch.tensor(bank.sources, device=bank.labels.device)[bank.labels % len(bank.sources)]
    domain = torch.full((n,), -1, device=bank.labels.device)
    for d in bank.sources:
        domain[bank.train_idx[d]] = d
    if (domain[bank.val_idx] >= 0).any():
        raise ValueError("source val overlaps source train")
    domain[bank.val_idx] = bank.domains.to(domain.device)[bank.val_idx]
    ok = (domain == home) | (luck < keep)
    for d in bank.sources:
        bank.train_idx[d] = bank.train_idx[d][ok[bank.train_idx[d]]]
    bank.val_idx = bank.val_idx[ok[bank.val_idx]]


class ClassTable:
    """Draws `k` images of each given class from a fixed pool, without repeats unless the class has fewer than `k`."""

    def __init__(self, pool, labels, num_classes):
        y = labels[pool]
        self.count = torch.bincount(y, minlength=num_classes)
        order = torch.argsort(y, stable=True)
        start = self.count.cumsum(0) - self.count
        self.rows = torch.full((num_classes, max(int(self.count.max()), 1)), -1, device=pool.device)
        self.rows[y[order], torch.arange(len(pool), device=pool.device) - start[y[order]]] = pool[order]

    def draw(self, classes, k, gen):
        n = self.count[classes][:, None]
        if (n == 0).any():
            raise ValueError("a chosen class has no image in this pool")
        rows, width = self.rows[classes], max(self.rows.shape[1], k)
        key = torch.rand(len(classes), width, generator=gen, device=rows.device)
        repeat = (key[:, :k] * n).long().clamp(max=n - 1)
        key = key.masked_fill(torch.arange(width, device=rows.device)[None] >= n, -1.0)
        distinct = key.topk(k, dim=1).indices
        return rows.gather(1, torch.where(n >= k, distinct, repeat)).flatten()


def reserve_probe_images(bank, frac, seed=12345, per_class=False):
    """Move `frac` of each source domain's training images into a probe-only pool.

    per_class: take `frac` of every class (at least one image), so that a class-balanced probe can always be drawn. Used for
    every Office-Home run, balanced or not; PACS keeps its original split.

    The split ignores the run seed, so every method and seed trains on the same reduced set.
    Works for FeatureBank and ImageBank. Returns {domain: indices}.
    """
    probe_idx = {}
    for d, idx in bank.train_idx.items():
        g = torch.Generator().manual_seed(seed + d)
        if per_class:
            y = bank.labels[idx]
            held = torch.zeros(len(idx), dtype=torch.bool, device=idx.device)
            for c in y.unique():
                m = torch.where(y == c)[0]
                held[m[torch.randperm(len(m), generator=g).to(idx.device)[:max(1, int(round(frac * len(m))))]]] = True
            probe_idx[d], bank.train_idx[d] = idx[held], idx[~held]
            continue
        perm = torch.randperm(len(idx), generator=g).to(idx.device)
        k = int(round(frac * len(idx)))
        probe_idx[d], bank.train_idx[d] = idx[perm[:k]], idx[perm[k:]]
    return probe_idx


def roles(step, sources):
    """Rotate source roles: returns (pair_domain_a, pair_domain_b, probe_domain)."""
    k = step % len(sources)
    probe = sources[k]
    a, b = [d for d in sources if d != probe]
    return a, b, probe
