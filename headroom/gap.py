"""Was there anything to gain on Reddit? And does a new judge help when the training data are narrow? Fixed on 26 December 2026, before any run. Plan: GAP.md

    python -m headroom.gap gap --data <shp14.pt> [--hh_cache <folder>]      step 1: how much do the target's own labels add?
    python -m headroom.gap methods --data <shp14.pt>                        step 2: only after a person has seen step 1
    python -m headroom.gap summary

Same linear model, features, optimiser, sampler and tuning as Job C (more_judges.py). New: only pairs with score ratio >= 2, at most 5 pairs per post
everywhere, and a "narrow" setting that trains on one subreddit. Nothing here changes earlier code or results.
"""
import argparse
import json
import os
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from scipy import stats

from . import core, data
from .core import BATCH, STEPS, WEIGHT_DECAY, Bank
from .judge_labels import tune

SEEDS, PER_JUDGE, MIN_RATIO, PER_POST = (0, 1, 2, 3, 4), 400, 2.0, 5
RIDGE, N_HESSIAN, REFRESH, FLOOR, CAP = 0.1, 2500, 200, 0.5, 3.0
GAP = ["source_only", "source_plus_target", "half_target", "target_only"]
METHODS = ["source_only", "random", "random_soft", "all_plus_judges", "source_plus_target", "tgp_original", "tgp_unseen", "tgp_fixed"]
JUDGED, SOFT = ("tgp_original", "tgp_unseen", "tgp_fixed"), ("random_soft", "tgp_fixed")
SPLIT, PILOT = "judge", ("train", "heldout")


@dataclass(frozen=True)
class GRun:
    method: str
    sources: tuple
    target: int
    lr: float
    seed: int


class Data:
    """A bank plus the rows that may be used: ratio >= min_ratio and at most 5 pairs per post. Halves of the target and the reserved
    prompts depend only on names, so they are the same as in all earlier Reddit experiments."""

    def __init__(self, bank, min_ratio):
        self.bank, self.names = bank, bank.domains
        ok = np.ones(len(bank.dom), dtype=bool) if min_ratio is None else bank.ratio >= min_ratio
        for d in range(len(bank.domains)):  # the training and judge samples already hold at most 5 per post; the held-out pairs do not
            rows = np.flatnonzero(ok & (bank.dom == d) & (bank.split != "band"))
            ok[rows] = False
            ok[rows[data.capped_sample(bank.group[rows].tolist(), len(rows), PER_POST, data.rng_for("gap-cap", bank.name, bank.domains[d], min_ratio))]] = True
        self.ok = ok
        self.judges = [d for d in range(len(self.names)) if (bank.split[bank.dom == d] == SPLIT).all()]
        self.targets = [d for d in range(len(self.names)) if d not in self.judges]

    def keep(self, rows):
        return rows[self.ok[rows]]

    def train(self, d, seed):
        return self.keep(self.bank.judge_split(d, "train", seed)[0])

    def reserved(self, d, seed):
        return self.keep(self.bank.judge_split(d, "train", seed)[1])

    def unseen(self, d, seed):
        rows = self.keep(np.flatnonzero((self.bank.dom == d) & (self.bank.split == SPLIT)))
        assert len(rows) >= PER_JUDGE, self.names[d]
        return np.sort(data.rng_for("gap-take", self.names[d], seed).permutation(rows)[:PER_JUDGE])

    def half(self, d, test):
        return self.keep(self.bank.target_rows(d, "train", test))

    def validation(self, d):
        return self.keep(np.flatnonzero((self.bank.dom == d) & (self.bank.split == "heldout")))


def pools(D, r):
    """(training lists that share a batch equally, extra rows, number of batch slots for the extra rows)"""
    own = [D.train(d, r.seed) for d in r.sources]
    if r.method == "target_only":
        return [D.half(r.target, False)], None, 0
    extra = (D.half(r.target, False) if r.method in ("source_plus_target", "half_target") else
             np.concatenate([D.unseen(d, r.seed) for d in D.judges]) if r.method == "all_plus_judges" else None)
    if extra is None:
        return own, None, 0
    share = 0.5 if r.method == "half_target" else len(extra) / (len(extra) + sum(map(len, own)))  # otherwise every pair is equally likely
    return own, extra, share


def judge_rows(D, r):
    """One list per judge domain. tgp_original uses them in turn, one per step; the others use all of them at every step, domains equally."""
    return [D.reserved(d, r.seed) for d in r.sources] if r.method == "tgp_original" else [D.unseen(d, r.seed) for d in D.judges]


def train(D, runs, steps=STEPS, batch=BATCH):
    """All runs together. Returns (weights in raw feature space [R, dim], steps without any positive score [R])."""
    bank, dev, R = D.bank, D.bank.device, len(runs)
    lr = torch.tensor([r.lr for r in runs], device=dev)[:, None]
    scale = torch.stack([bank.inv_sigma(list(r.sources), "train") for r in runs])
    P = [pools(D, r) for r in runs]
    K = max(len(p[0]) for p in P)
    flat, where, size, table = [], {}, 0, torch.zeros(R, K + 1, 2, dtype=torch.long)
    for i, (own, extra, _) in enumerate(P):
        for k, rows in [*enumerate(own), *([] if extra is None else [(K, extra)])]:
            key = rows.tobytes()
            if key not in where:
                where[key] = (size, len(rows))
                flat.append(rows)
                size += len(rows)
            table[i, k] = torch.tensor(where[key])
    flat, table = torch.from_numpy(np.concatenate(flat)).to(dev), table.to(dev)
    count = torch.tensor([len(p[0]) for p in P], device=dev)[:, None]
    n_extra = torch.tensor([round(batch * p[2]) for p in P], device=dev)[:, None]
    seeds = sorted({r.seed for r in runs})
    U, Z = (torch.stack([bank.draws(s, steps, batch)[i] for s in seeds], 1) for i in (0, 1))
    which = torch.tensor([seeds.index(r.seed) for r in runs], device=dev)

    def flags(names):
        return torch.tensor([r.method in names for r in runs], device=dev)
    weighted, soft, turning = flags(("random", "random_soft", *JUDGED)), flags(SOFT)[:, None], flags(("tgp_original",))[:, None] & (count > 1)
    judged, fixed = [i for i, r in enumerate(runs) if r.method in JUDGED], [i for i, r in enumerate(runs) if r.method == "tgp_fixed"]
    if judged:
        jt, lists = torch.tensor(judged, device=dev), [judge_rows(D, runs[i]) for i in judged]
        rows = np.unique(np.concatenate([x for l in lists for x in l]))
        M = torch.zeros(len(judged), max(map(len, lists)), len(rows))  # [run, judge domain, pair]: 1 / size of the domain
        for a, l in enumerate(lists):
            for k, x in enumerate(l):
                M[a, k, np.searchsorted(rows, x)] = 1 / len(x)
        M, XJ, n_dom = M.to(dev), bank.X[torch.from_numpy(rows).to(dev)], torch.tensor([len(l) for l in lists], device=dev)
        turn_j, at = flags(("tgp_original",))[jt], torch.arange(len(judged), device=dev)
        every = M.sum(1) / n_dom[:, None]
    if fixed:
        ft, pos_in = torch.tensor(fixed, device=dev), torch.tensor([judged.index(i) for i in fixed], device=dev)
        HX = []
        for i in fixed:  # the training pairs of the Hessian: a fixed sample, source domains equally
            r, n = runs[i], len(runs[i].sources)
            HX.append(np.concatenate([data.rng_for("gap-hessian", D.names[d], r.seed).choice(D.train(d, r.seed), N_HESSIAN // n, replace=len(D.train(d, r.seed)) < N_HESSIAN // n)
                                      for d in r.sources]))
        HX, L = torch.from_numpy(np.stack(HX)).to(dev), None

    W, empty = torch.zeros(R, bank.X.shape[1], device=dev), torch.zeros(R, device=dev)
    slot = torch.arange(batch, device=dev)[None]
    for t in range(steps):
        turn = t % count
        n = torch.where(turning, count - 1, count)
        k = (slot + t) % n
        k = torch.where(turning & (k >= turn), k + 1, k)  # tgp_original: this step's judge domain is not in the batch
        k = torch.where(slot < n_extra, K, k)
        start, length = table.gather(1, k[..., None].expand(-1, -1, 2)).unbind(-1)
        rows_t = flat[start + (U[t, which] * length).long().clamp(max=length - 1)]
        d = bank.X[rows_t] * scale[:, None]
        res = torch.sigmoid(-torch.bmm(d, W[..., None])[..., 0])
        score = Z[t, which].clone()
        if judged:
            active = torch.where(turn_j[:, None], M[at, t % n_dom], every)
            G = ((torch.sigmoid(-((W[jt] * scale[jt]) @ XJ.T)) * active) @ XJ) * scale[jt]
            if fixed:
                if t % REFRESH == 0:
                    L = torch.stack([hessian_factor(bank.X[HX[a]] * scale[i], W[i]) for a, i in enumerate(fixed)])
                G[pos_in] = torch.cholesky_solve(G[pos_in][..., None], L)[..., 0]
            score[jt] = res[jt] * torch.bmm(d[jt], G[..., None])[..., 0]
        pos = score.clamp_min(0)
        mean = pos.mean(1, keepdim=True)
        w = torch.where(mean > 0, pos / mean.clamp_min(1e-30), torch.zeros_like(pos))
        empty += weighted & (mean[:, 0] <= 0)
        w = torch.where(soft, FLOOR + (1 - FLOOR) * w.clamp_max(CAP), w)
        w = torch.where(weighted[:, None], w, torch.ones_like(w))
        grad = -torch.bmm((w * res)[:, None], d)[:, 0] / batch + WEIGHT_DECAY * W
        W -= lr * (1 - t / steps) * grad
    if not torch.isfinite(W).all():
        raise RuntimeError("training diverged")
    return W * scale, empty


def hessian_factor(x, w):
    """Cholesky factor of H + 0.1 * trace(H)/d * I; H = Hessian of the logistic loss on the pairs x."""
    p = torch.sigmoid(x @ w)
    H = (x * (p * (1 - p))[:, None]).T @ x / len(x)
    return torch.linalg.cholesky(H + RIDGE * H.trace() / len(H) * torch.eye(len(H), device=H.device))


def source_accuracy(D, r, w):
    """Mean accuracy on the held-out pairs of the TRAINING domains. Neither the target nor a judge subreddit is used."""
    return float(np.mean([core.correct(D.bank, w[None], D.validation(d)).mean().item() for d in r.sources]))


def shp_cells(D):
    """(setting, sources, target, seed). Narrow: every seed trains on a different one of the other five subreddits."""
    out = []
    for t in D.targets:
        rest = [d for d in D.targets if d != t]
        for s in SEEDS:
            out += [("narrow", (rest[s],), t, s), ("broad", tuple(rest), t, s)]
    return out


def hh_cells(D):
    harmless, helpful = [d for d in D.targets if D.names[d].startswith("harmless")], [d for d in D.targets if D.names[d].startswith("helpful")]
    return [("helpful to harmless", tuple(helpful), t, s) for t in harmless for s in SEEDS] + [("harmless to helpful", tuple(harmless), t, s) for t in helpful for s in SEEDS]


def work(D, cells, methods, path, extra, steps, size):
    """Tunes every method in every cell. One file per (setting, target), so it resumes."""
    os.makedirs(path, exist_ok=True)
    for setting, t in dict.fromkeys((c[0], c[2]) for c in cells):
        p = os.path.join(path, f"{setting}__{D.names[t]}.json".replace(" ", "_"))
        if os.path.exists(p):
            continue
        t0, mine = time.time(), [c for c in cells if (c[0], c[2]) == (setting, t)]

        def chunks(_, runs, steps, size):
            for i in range(0, len(runs), size):
                W, empty = train(D, runs[i:i + size], steps)
                yield from zip(runs[i:i + size], W, empty.tolist())
        specs = {(m, c[3]): (lambda lr, m=m, c=c: GRun(m, c[1], c[2], lr, c[3])) for m in methods for c in mine}
        best = tune(None, specs, steps, size, evaluate=lambda _, r, w: source_accuracy(D, r, w), chunks=chunks)
        test, rows = D.half(t, True), []
        for (m, s), (val, lr, r, w, empty, edge) in best.items():
            own, more, share = pools(D, r)
            rows.append({**extra, "setting": setting, "target": D.names[t], "sources": "+".join(D.names[d] for d in r.sources), "seed": s, "method": m,
                         "acc": 100 * core.correct(D.bank, w[None], test).mean().item(), "source_val": 100 * val, "lr": lr, "at_edge": bool(edge), "empty_steps": int(empty),
                         "n_test": len(test), "n_source": sum(map(len, own)), "n_extra": 0 if more is None else len(more), "extra_share": share, "steps": steps,
                         "gpu": torch.cuda.get_device_name(D.bank.device) if str(D.bank.device).startswith("cuda") else "cpu"})
        with open(p + ".tmp", "w") as f:
            json.dump(rows, f, indent=1)
        os.replace(p + ".tmp", p)
        print(f"{path}: {setting} -> {D.names[t]}: {time.time() - t0:.0f} s", flush=True)


def shp_bank(path, device):
    b = torch.load(path, weights_only=False)
    return Bank(b["features"], b["chosen"], b["rejected"], b["domain"], b["split"], b["group"], b["ratio"], "shp", device)


def hh_bank(cache, device):
    df, b = pd.read_parquet(os.path.join(cache, "hh_pairs.parquet")), torch.load(os.path.join(cache, "hh_features.pt"), weights_only=False)
    assert len(b["chosen"]) == len(df)
    return Bank(b["features"], b["chosen"], b["rejected"], df["domain"].tolist(), df["split"], df["group"], df["ratio"], "hh", device)


# ---------------------------------------------------------------- summary
def interval(x):
    x = np.asarray(x, dtype=float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / len(x) ** 0.5
    return x.mean(), x.mean() - h, x.mean() + h


def show(x):
    return "{:+.2f} [{:+.2f}, {:+.2f}]".format(*interval(x))


def load(path):
    out = []
    for p in sorted(os.listdir(path) if os.path.isdir(path) else []):
        if p.endswith(".json"):
            with open(os.path.join(path, p)) as f:
                out += json.load(f)
    return pd.DataFrame(out)


def claims(a):
    """The claim rules of GAP.md. 'x beats y': the 95% interval of x - y over the targets lies above 0."""
    def beats(x, y):
        return bool(interval(a.loc[x] - a.loc[y])[1] > 0)
    out, base = [], "source_only"
    if beats("tgp_unseen", "random") and beats("tgp_unseen", base) and not beats("tgp_unseen", "all_plus_judges"):
        out.append("weighting passes on useful information from unseen judges; we found no advantage over training on the judge pairs"
                   + ("; training on them is better" if beats("all_plus_judges", "tgp_unseen") else ""))
    if beats("tgp_unseen", "random") and not beats("tgp_unseen", base):
        out.append("tgp_unseen: better than random weights, no gain over plain training")
    none = not any(beats(m, "random") for m in JUDGED)
    if none and beats("all_plus_judges", base):
        out.append("the judge data was useful, but weighting could not deliver it")
    if none and not any(beats(m, base) for m in (*JUDGED, "all_plus_judges")):
        out.append("uninformative")
    if beats("tgp_fixed", "random") and not beats("tgp_fixed", "random_soft"):
        out.append("tgp_fixed: milder weights explain the gain, not the judge")
    return out or ["OTHER OUTCOME: report the numbers and ask"]


def summary(out):
    for name in ("gap/shp_ratio2", "gap/shp_all_ratios", "gap/hh"):
        df = load(os.path.join(out, name))
        if df.empty:
            continue
        print(f"\n=== {name}: {len(df)} tuned runs; rates at an edge {df.at_edge.sum()}; GPU {', '.join(df.gpu.unique())}")
        for setting, x in df.groupby("setting", sort=False):
            a = x.pivot_table(index="method", columns="target", values="acc").reindex(GAP)
            print(f"\n{setting}: accuracy on the target's test half, %\n" + a.assign(average=a.mean(1)).round(2).to_string())
            over = "target" if x.target.nunique() > 2 else "seed"
            b = x.pivot_table(index="method", columns=over, values="acc")
            for m in GAP[1:]:
                print(f"  {m + ' - source_only':<36} {show(b.loc[m] - b.loc['source_only'])}  over {b.shape[1]} {over}s{'   <-- MAIN' if m == GAP[1] else ''}")
    df = load(os.path.join(out, "methods"))
    if df.empty:
        return
    print(f"\n=== step 2: {len(df)} of 480 tuned runs; rates at an edge {df.at_edge.sum()}; GPU {', '.join(df.gpu.unique())}")
    A = {s: x.pivot_table(index="method", columns="target", values="acc").reindex(METHODS) for s, x in df.groupby("setting", sort=False)}
    for s, a in A.items():
        print(f"\n{s}: accuracy on the target's test half, %\n" + a.assign(average=a.mean(1)).round(2).to_string())
    print("\nMAIN COMPARISONS, 95% t-interval over the 6 targets")
    for i, (s, x, y, says) in enumerate([("narrow", "tgp_unseen", "random", "above 0"), ("narrow", "tgp_fixed", "random", "above 0"),
                                         ("narrow", "tgp_unseen", "all_plus_judges", "not above 0"), ("broad", "tgp_fixed", "random", "includes 0")], 1):
        d = A[s].loc[x] - A[s].loc[y]
        _, lo, hi = interval(d)
        held = {"above 0": lo > 0, "not above 0": lo <= 0, "includes 0": lo <= 0 <= hi}[says]
        print(f"  {i} {s}: {x} - {y:<18} {show(d)}   predicted: {says} -> {'held' if held else 'FAILED'}")
    print("  5 narrow: tgp_unseen - source_only ('all')   " + show(A["narrow"].loc["tgp_unseen"] - A["narrow"].loc["source_only"]) + "   added 26 December, no prediction")
    print("\nCLAIM RULES (narrow), fixed in GAP.md:\n  " + "\n  ".join(claims(A["narrow"])))
    print("\nother comparisons")
    for s in A:
        for x, y in [(m, "random") for m in METHODS if m != "random"] + [("tgp_fixed", "random_soft"), ("tgp_unseen", "source_only"), ("tgp_fixed", "source_only"),
                                                                         ("tgp_fixed", "all_plus_judges"), ("tgp_fixed", "tgp_unseen"), ("tgp_unseen", "tgp_original")]:
            print(f"  {s}: {x + ' - ' + y:<38} {show(A[s].loc[x] - A[s].loc[y])}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["gap", "methods", "summary"])
    ap.add_argument("--data", default="data/shp14.pt")
    ap.add_argument("--hh_cache", default=None)
    ap.add_argument("--out", default="results/gap")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--size", type=int, default=70, help="runs trained together")
    ap.add_argument("--steps", type=int, default=STEPS, help="only for smoke tests")
    a = ap.parse_args()
    if a.what == "summary":
        summary(a.out)
    else:
        bank = shp_bank(a.data, a.device)
        if a.what == "methods":
            D = Data(bank, MIN_RATIO)
            work(D, shp_cells(D), METHODS, os.path.join(a.out, "methods"), {"data": "shp", "min_ratio": MIN_RATIO}, a.steps, a.size)
        else:
            for name, ratio in (("shp_ratio2", MIN_RATIO), ("shp_all_ratios", None)):
                D = Data(bank, ratio)
                work(D, shp_cells(D), GAP, os.path.join(a.out, "gap", name), {"data": "shp", "min_ratio": ratio}, a.steps, a.size)
            if a.hh_cache:
                del bank, D
                D = Data(hh_bank(a.hh_cache, a.device), None)
                work(D, hh_cells(D), GAP, os.path.join(a.out, "gap", "hh"), {"data": "hh", "min_ratio": None}, a.steps, a.size)
