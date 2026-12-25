"""Linear reward models trained many at a time.

Pair i has feature difference d_i = f(chosen) - f(rejected); a flipped label means -d_i. With reward r(x) = w.(x/sigma):
    margin m_i = w.(d_i/sigma),   loss = -log sigmoid(m_i),   gradient = -(1 - sigmoid(m_i)) d_i/sigma
Usefulness of a training pair = (its gradient) . (mean gradient of the judge pairs), computed on the FULL judge set at
every step. Weights are max(u, 0) rescaled to mean 1 in the batch. If no pair has positive usefulness the step is
skipped (weights 0) and counted: falling back to uniform weights was one of the bugs in the original TGP code.

Batches depend only on (training seed, step), so methods that draw from the same pool see the same batches, and a run
gives the same result whichever other runs it is trained with.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from .data import rng_for

SOURCE_ONLY = ["all", "uniform", "random", "filter", "judge_mixed", "judge_transfer"]
ANALYSIS = ["perfect", "target_only"]  # use target labels; never competing methods
METHODS = SOURCE_ONLY + ANALYSIS
ALL_METHODS = METHODS + ["judge_only"]  # judge_only: trained openly on the judge pairs (judge_labels.py)
JUDGED = {"judge_mixed", "judge_transfer", "perfect"}
ALL_PAIRS = {"all", "filter", "perfect"}  # the others leave out the prompts reserved for judges
BATCH, STEPS, WEIGHT_DECAY, DROP, JUDGE_SHARE = 256, 1500, 1e-3, 0.3, 0.2


@dataclass(frozen=True)
class Run:
    method: str
    target: int                 # held-out domain
    lr: float
    q: float = 0.0              # share of flipped source labels
    data_seed: int = 0          # which labels are flipped, and which prompts are reserved for judges
    train_seed: int = 0         # batch order and random weights
    pool: str = "train"         # "train", or a score-ratio band
    skip: Optional[int] = None  # second held-out domain (E3)
    judge_q: Optional[float] = None  # share of flipped labels on the judge pairs; None = same as q (judge_labels.py)


class Bank:
    """All pairs of a dataset on one device, with the index sets every run needs."""

    def __init__(self, features, chosen, rejected, domain, split, group, ratio, name="", device="cpu"):
        self.device, self.name = device, name
        self.F, self.c, self.j = features.to(device), chosen.to(device), rejected.to(device)
        self.X = self.F[self.c].float() - self.F[self.j].float()
        self.domains = list(dict.fromkeys(domain))
        self.dom = np.array([self.domains.index(d) for d in domain])
        self.split, self.group, self.ratio = np.asarray(split), np.asarray(group), np.asarray(ratio, dtype=float)
        self.band = np.where(self.split == "band", np.where(self.ratio < 1.25, "1.0-1.25", np.where(self.ratio < 2, "1.25-2", "2+")), "")
        # fixed split of every domain by post: half A may be used by perfect / target_only, half B is the test set
        self.half_b = np.zeros(len(self.dom), dtype=bool)
        for d in range(len(self.domains)):
            g = np.unique(self.group[(self.dom == d) & (self.split != "band")])
            b = rng_for("half", name, self.domains[d]).permutation(len(g))[len(g) // 2:]
            self.half_b[(self.dom == d) & np.isin(self.group, g[b])] = True
        self._cache = {}

    def _memo(self, key, make):
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    def train_rows(self, d, pool):
        return np.flatnonzero((self.dom == d) & ((self.split == "train") if pool == "train" else (self.band == pool)))

    def target_rows(self, d, pool, test):
        """Half A or B of a target domain. In E2 (a band pool) only confident pairs, ratio >= 2."""
        ok = (self.dom == d) & (self.split != "band") & (self.half_b == test)
        return np.flatnonzero(ok if pool == "train" else ok & (self.ratio >= 2))

    def source_eval_rows(self, d, pool):
        """Every pair of a source domain that E3 may score when that domain was left out of training."""
        return np.flatnonzero((self.dom == d) & ((self.split != "band") if pool == "train" else (self.band == pool)))

    def signs(self, q, data_seed):
        """+1 / -1 per pair. Exactly q of each (domain, split, band) cell is flipped; the flips are nested in q."""
        def make():
            s = np.ones(len(self.dom), dtype=np.int8)
            for d in range(len(self.domains)):
                for sp in ("train", "heldout", "1.0-1.25", "1.25-2", "2+"):
                    rows = np.flatnonzero((self.dom == d) & ((self.split == sp) | (self.band == sp)))
                    order = rng_for("flip", self.name, self.domains[d], sp, data_seed).permutation(len(rows))
                    s[rows[order[:int(round(q * len(rows)))]]] = -1
            return torch.from_numpy(s).to(self.device)
        return self._memo(("sign", q, data_seed), make)

    def judge_split(self, d, pool, data_seed):
        """(training rows, judge rows): a fifth of the prompts, not of the pairs, is reserved."""
        def make():
            rows = self.train_rows(d, pool)
            g = np.unique(self.group[rows])
            r = rng_for("judge", self.name, self.domains[d], pool, data_seed).permutation(len(g))
            judge = np.isin(self.group[rows], g[r[:int(round(JUDGE_SHARE * len(g)))]])
            return rows[~judge], rows[judge]
        return self._memo(("judge", d, pool, data_seed), make)

    def inv_sigma(self, sources, pool):
        """1 / standard deviation of the features of the source training responses (the mean cancels in a difference)."""
        def moments(d):
            rows = torch.from_numpy(self.train_rows(d, pool)).to(self.device)
            f = self.F[torch.cat([self.c[rows], self.j[rows]])].double()
            return len(f), f.sum(0), (f ** 2).sum(0)

        def make():
            n, a, b = map(sum, zip(*[self._memo(("mom", d, pool), lambda d=d: moments(d)) for d in sources]))
            return (1 / (b / n - (a / n) ** 2).clamp_min(1e-12).sqrt()).float()
        return self._memo(("sigma", tuple(sources), pool), make)

    def draws(self, train_seed, steps, batch):
        """Uniform and normal numbers for every step, from a CPU generator (same on every machine)."""
        def make():
            g = torch.Generator().manual_seed(int(rng_for("draws", train_seed).integers(2 ** 62)))
            u, z = torch.rand(steps, batch, generator=g), torch.randn(steps, batch, generator=g)
            return u.to(self.device), z.to(self.device)
        return self._memo(("draws", train_seed, steps, batch), make)


def sources_of(bank, run):
    return [d for d in range(len(bank.domains)) if d not in (run.target, run.skip)]


def pool_lists(bank, run):
    """Row lists the run trains on, one per domain (batches are drawn equally from them)."""
    if run.method == "target_only":
        return [bank.target_rows(run.target, run.pool, test=False)]
    if run.method in ALL_PAIRS:
        return [bank.train_rows(d, run.pool) for d in sources_of(bank, run)]
    part = 1 if run.method == "judge_only" else 0
    return [bank.judge_split(d, run.pool, run.data_seed)[part] for d in sources_of(bank, run)]


def judge_lists(bank, run):
    if run.method == "perfect":
        return [bank.target_rows(run.target, run.pool, test=False)]
    return [bank.judge_split(d, run.pool, run.data_seed)[1] for d in sources_of(bank, run)]


def batch_weights(method_id, loss, useful, noise):
    """Weights [R, B] with mean 1 for one step, and which runs had no positive score."""
    w = torch.ones_like(loss)
    f = method_id == METHODS.index("filter")
    if f.any():
        k = int(round(DROP * loss.shape[1]))
        # stable sort: at step 0 all losses are equal, and topk breaks such ties differently on different machines
        worst = loss[f].sort(dim=1, descending=True, stable=True).indices[:, :k]
        keep = torch.ones_like(loss[f]).scatter_(1, worst, 0.0)
        w[f] = keep * loss.shape[1] / (loss.shape[1] - k)
    score = torch.where((method_id == METHODS.index("random"))[:, None], noise, useful)
    scored = torch.isin(method_id, torch.tensor([METHODS.index(m) for m in ("random", *sorted(JUDGED))], device=loss.device))
    pos = score.clamp_min(0)
    mean = pos.mean(1, keepdim=True)
    w[scored] = torch.where(mean > 0, pos / mean.clamp_min(1e-30), torch.zeros_like(pos))[scored]
    return w, scored & (mean[:, 0] <= 0)


def train(bank, runs, steps=STEPS, batch=BATCH, watch=None):
    """Train all runs together. Returns (weights in raw feature space [R, D], number of skipped steps [R]).

    watch(t, judged run ids, w, res, d, G): optional, called at every step with what the judged runs see; it must not change anything."""
    dev, R = bank.device, len(runs)
    ids = torch.tensor([ALL_METHODS.index(r.method) for r in runs], device=dev)
    lr = torch.tensor([r.lr for r in runs], device=dev)[:, None]
    scale = torch.stack([bank.inv_sigma(sources_of(bank, r), r.pool) for r in runs])
    # training pools: one flat list of rows, with (start, length) per run and domain
    lists, flat, table, count = {}, [], torch.zeros(R, len(bank.domains), 2, dtype=torch.long), []
    size = 0
    for i, r in enumerate(runs):
        pools = pool_lists(bank, r)
        count.append(len(pools))
        for k, rows in enumerate(pools):
            key = rows.tobytes()
            if key not in lists:
                lists[key] = (size, len(rows))
                flat.append(rows)
                size += len(rows)
            table[i, k] = torch.tensor(lists[key])
    flat, table, count = torch.from_numpy(np.concatenate(flat)).to(dev), table.to(dev), torch.tensor(count, device=dev)
    transfer = ids == METHODS.index("judge_transfer")
    def judge_signs(r):
        return bank.signs(r.q if r.judge_q is None else r.judge_q, r.data_seed)
    signs = {k: bank.signs(*k) for k in {(r.q, r.data_seed) for r in runs}}
    # target labels (perfect, target_only) are never flipped
    sign_of = [torch.ones_like(bank.signs(0.0, 0)) if r.method == "target_only" else judge_signs(r) if r.method == "judge_only"
               else signs[r.q, r.data_seed] for r in runs]
    S = torch.stack(sign_of)
    seeds = sorted({r.train_seed for r in runs})
    U, Z = (torch.stack([bank.draws(x, steps, batch)[i] for x in seeds], 1) for i in (0, 1))  # [steps, seeds, batch]
    which = torch.tensor([seeds.index(r.train_seed) for r in runs], device=dev)

    judged = [i for i, r in enumerate(runs) if r.method in JUDGED]
    if judged:
        jl = [judge_lists(bank, runs[i]) for i in judged]
        jrows = np.unique(np.concatenate([x for l in jl for x in l]))
        n_k = max(map(len, jl))
        member = torch.zeros(len(judged), len(jrows), dtype=torch.long)  # 0 = unused, k + 1 = k-th judge domain
        inv_n = torch.zeros(len(judged), n_k + 1)
        for a, l in enumerate(jl):
            for k, rows in enumerate(l):
                member[a, np.searchsorted(jrows, rows)] = k + 1
                inv_n[a, k + 1] = 1 / len(rows)
        member, inv_n = member.to(dev), inv_n.to(dev)
        jrows = torch.from_numpy(jrows).to(dev)
        XJ, jt = bank.X[jrows], torch.tensor(judged, device=dev)
        SJ = torch.stack([torch.ones(len(jrows), device=dev) if runs[i].method == "perfect" else judge_signs(runs[i])[jrows].float() for i in judged])
        is_tr, n_dom = transfer[jt], torch.tensor([len(l) for l in jl], device=dev)

    W, skipped = torch.zeros(R, bank.X.shape[1], device=dev), torch.zeros(R, device=dev)
    slot = torch.arange(batch, device=dev)[None]
    for t in range(steps):
        turn = t % count  # judge_transfer: position of this step's judge domain
        n = torch.where(transfer, count - 1, count)
        k = (slot + t) % n[:, None]
        k = torch.where(transfer[:, None] & (k >= turn[:, None]), k + 1, k)
        start, length = table.gather(1, k[..., None].expand(-1, -1, 2)).unbind(-1)
        rows = flat[start + (U[t, which] * length).long().clamp(max=length - 1)]
        d = bank.X[rows] * scale[:, None] * S.gather(1, rows)[..., None]
        m = torch.bmm(d, W[..., None])[..., 0]
        res = torch.sigmoid(-m)
        useful = torch.zeros_like(m)
        if judged:
            rj = torch.sigmoid(-SJ * ((W[jt] * scale[jt]) @ XJ.T))
            active = inv_n.clone()
            active[~is_tr] /= n_dom[~is_tr][:, None]
            if is_tr.any():
                only = torch.zeros_like(active).scatter_(1, turn[jt][:, None] + 1, 1.0)
                active = torch.where(is_tr[:, None], active * only, active)
            G = ((rj * SJ * active.gather(1, member)) @ XJ) * scale[jt]
            useful[jt] = res[jt] * torch.bmm(d[jt], G[..., None])[..., 0]
        w, none = batch_weights(ids, torch.nn.functional.softplus(-m), useful, Z[t, which])
        skipped += none
        if watch is not None and judged:
            watch(t, judged, w[jt], res[jt], d[jt], G)
        grad = -torch.bmm((w * res)[:, None], d)[:, 0] / batch + WEIGHT_DECAY * W
        W -= lr * (1 - t / steps) * grad
    if not torch.isfinite(W).all():
        raise RuntimeError("training diverged")
    return W * scale, skipped


def correct(bank, W, rows, sign=None):
    """[R, n] in {0, 0.5, 1}: is each pair ranked in the order of its (possibly flipped) label?"""
    rows = torch.from_numpy(rows).to(bank.device)
    m = W @ bank.X[rows].T
    if sign is not None:
        m = m * sign[rows].float()
    return (m > 0).float() + 0.5 * (m == 0).float()
