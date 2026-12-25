"""Job C of 26 December: do more judge domains help TGP? Fixed on 25 December 2026, before any run. Plan: DEC26.md

    python -m headroom.more_judges prepare --out <folder>                     once, on the machine with the SHP cache; writes shp14.pt (no text)
    python -m headroom.more_judges run --data shp14.pt --out <folder> [--shard 0/2]      30 parts (5 seeds x 6 targets), 11 methods each; resumes
    python -m headroom.more_judges summary --out <folder>

Targets: the 6 pilot subreddits, each held out in turn; training on the other 5, clean labels. Judges: the 8 subreddits with the most training pairs among
the other 12. They are never targets. Every method trains on the SAME pairs: the 5 sources without the fifth of prompts that is reserved for tgp_trained.
  tgp_unseen_K   judge = N pairs from K = 1, 2, 4, 8 unseen subreddits (N / K from each; larger K extends smaller K; the order is random per seed)
  tgp_trained    judge = N reserved pairs of the 5 training subreddits (as equal as possible)
  random, all    random weights; plain training
  all_plus_K     plain training on the same pairs plus the N judge pairs of tgp_unseen_K, every pair equally likely
The whole judge set is used at every step and its domains count equally. Learning rate: tuned per method, target and seed on the held-out pairs of the 5
sources only; the grid is extended if the best rate is at its edge. Agreement: Spearman correlation, within the batch, of the judge's scores with the
usefulness for the labelled target half, at 5 checkpoints of 12 steps each. Accuracy: the other target half.
"""
import argparse
import json
import os
import time
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from scipy import stats

from . import core, data
from .core import BATCH, STEPS, WEIGHT_DECAY, Bank, Run
from .judge_labels import tune

KS, SEEDS, N_TARGETS, N_JUDGES, MAX_JUDGE = (1, 2, 4, 8), (0, 1, 2, 3, 4), 6, 8, 3200
METHODS = [f"tgp_unseen_{k}" for k in KS] + ["tgp_trained", "random", "all"] + [f"all_plus_{k}" for k in KS]
CHECK_AT, CHECK_STEPS = (50, 250, 500, 1000, 1450), 12


# ---------------------------------------------------------------- data (needs the text; run once)
def judge_pairs():
    """(table of the judge pairs, N). N: the largest multiple of 8 up to 3,200 that every judge can supply with at most 5 pairs per post."""
    pilot = data.load("shp")
    targets = list(dict.fromkeys(pilot["domain"]))
    from huggingface_hub import HfApi
    repo = "stanfordnlp/SHP"
    try:
        names = sorted({f.split("/")[0] for f in HfApi().list_repo_files(repo, repo_type="dataset", revision=data.REVISION[repo]) if f.endswith("/train.json")})
    except Exception:  # offline: use the local copy
        names = sorted(p for p in os.listdir(os.path.dirname(os.path.dirname(data.fetch(repo, "askengineers/train.json")))) if not p.endswith((".md", ".gitattributes")))
    rows = {d: list(data._jsonl(data.fetch(repo, f"{d}/train.json"))) for d in names if d not in targets}
    chosen = sorted(rows, key=lambda d: (-len(rows[d]), d))[:N_JUDGES]
    out = []
    for d in chosen:
        for r in rows[d]:
            a, b = r["human_ref_A"], r["human_ref_B"]
            a_wins = r["labels"] == 1
            assert (r["score_A"] > r["score_B"]) == a_wins or r["score_A"] == r["score_B"]
            out.append((d, "judge", r["post_id"], r["history"], a if a_wins else b, b if a_wins else a, r["score_ratio"]))
    df = pd.DataFrame(out, columns=["domain", "split", "group", "prompt", "chosen", "rejected", "ratio"])
    many = df.groupby("prompt")["domain"].nunique()
    df = df[~df["prompt"].isin(set(many[many > 1].index) | set(pilot["prompt"]))].reset_index(drop=True)
    df["group"] = df.groupby("prompt")["group"].transform("first")
    can = {d: sum(min(5, n) for n in Counter(df.loc[df.domain == d, "group"]).values()) for d in chosen}
    n = min(min(can.values()), MAX_JUDGE) // max(KS) * max(KS)
    print("training pairs:", {d: len(rows[d]) for d in chosen}, "\nusable with at most 5 per post:", can, f"\nN = {n}")
    parts = []
    for d in chosen:
        part = df[df.domain == d]
        parts.append(part.iloc[data.capped_sample(part["group"].tolist(), n, 5, data.rng_for("dec26-judge", d))])
    return pd.concat(parts, ignore_index=True), n


def prepare(out, device):
    from . import features
    pilot, blob = data.load("shp"), torch.load(os.path.join(data.CACHE, "shp_features.pt"))
    assert len(blob["chosen"]) == len(pilot) and blob["revision"] == features.MODEL_REVISION
    keep = np.flatnonzero(pilot["split"].values != "band")
    judges, n = judge_pairs()
    texts, c, j = features.unique_texts(judges)
    tok, model = features.load_model(device)
    old, oc, oj = features.unique_texts(pilot.iloc[keep[:40]])  # the same settings must reproduce the stored features
    diff = (features.run_texts(tok, model, old, device).float()[oc] - blob["features"][blob["chosen"][keep[:40]]].float()).abs().max().item()
    print(f"largest difference to the stored features on 40 old texts: {diff:.4f} (feature scale {blob['features'].float().std():.2f})", flush=True)
    t = time.time()
    f = torch.cat([features.run_texts(tok, model, texts[i:i + 2048], device) for i in range(0, len(texts), 2048)])
    print(f"{len(texts)} judge texts in {time.time() - t:.0f} s", flush=True)
    used, back = np.unique(np.concatenate([blob["chosen"][keep], blob["rejected"][keep]]), return_inverse=True)
    m = len(keep)
    table = pd.concat([pilot.iloc[keep], judges], ignore_index=True)
    torch.save({"features": torch.cat([blob["features"][torch.from_numpy(used)], f]).half(),
                "chosen": torch.from_numpy(np.concatenate([back[:m], len(used) + c])), "rejected": torch.from_numpy(np.concatenate([back[m:], len(used) + j])),
                "domain": table["domain"].tolist(), "split": table["split"].tolist(), "group": table["group"].astype(str).tolist(), "ratio": table["ratio"].tolist(),
                "n_judge": n, "model": features.MODEL, "revision": features.MODEL_REVISION, "check": diff}, os.path.join(out, "shp14.pt"))
    print("wrote", os.path.join(out, "shp14.pt"), table.groupby(["domain", "split"], sort=False).size().to_dict())


# ---------------------------------------------------------------- runs
class Data:
    """The pilot bank (its splits depend only on names, so they are the same as before) plus the judge pairs."""

    def __init__(self, blob, device):
        split = np.asarray(blob["split"])
        self.is_judge = split == "judge"
        self.bank = Bank(blob["features"], blob["chosen"], blob["rejected"], blob["domain"], split, blob["group"], blob["ratio"], "shp", device)
        self.names, self.n = self.bank.domains, blob["n_judge"]
        self.judges = [d for d in range(len(self.names)) if (self.is_judge & (self.bank.dom == d)).any()]
        self.targets = [d for d in range(len(self.names)) if d not in self.judges]

    def sources(self, target):
        return [d for d in self.targets if d != target]

    def order(self, seed):
        return [self.judges[i] for i in data.rng_for("dec26-order", seed).permutation(len(self.judges))]

    def judge(self, method, target, seed):
        """Row lists of the N judge pairs, one per judge domain."""
        kind, k = method.rsplit("_", 1)
        if method == "tgp_trained":
            src = self.sources(target)
            size = [self.n // len(src) + (i < self.n % len(src)) for i in range(len(src))]
            return [np.sort(data.rng_for("dec26-reserved", self.names[d], seed).permutation(self.bank.judge_split(d, "train", seed)[1])[:s]) for d, s in zip(src, size)]
        out = []
        for d in self.order(seed)[:int(k)]:
            rows = np.flatnonzero(self.is_judge & (self.bank.dom == d))
            out.append(np.sort(data.rng_for("dec26-take", self.names[d], seed).permutation(rows)[:self.n // int(k)]))
        return out


@dataclass(frozen=True)
class JRun:
    method: str
    target: int
    lr: float
    seed: int


def train(D, runs, steps=STEPS, batch=BATCH, check_at=()):
    """All runs together. Same optimiser, sampler and weight rule as core.train. Returns (weights in raw feature space [R, dim], skipped steps [R],
    agreement [R, len(check_at)] - NaN for runs without a judge)."""
    bank, dev, R = D.bank, D.bank.device, len(runs)
    lr = torch.tensor([r.lr for r in runs], device=dev)[:, None]
    scale = torch.stack([bank.inv_sigma(D.sources(r.target), "train") for r in runs])
    pools = [[bank.judge_split(d, "train", r.seed)[0] for d in D.sources(r.target)] for r in runs]
    K = len(pools[0])
    extra = [np.concatenate(D.judge(r.method, r.target, r.seed)) if r.method.startswith("all_plus") else None for r in runs]
    flat, where, size, table = [], {}, 0, torch.zeros(R, K + 1, 2, dtype=torch.long)
    for i in range(R):
        for k, rows in enumerate([*pools[i], *([] if extra[i] is None else [extra[i]])]):
            key = rows.tobytes()
            if key not in where:
                where[key] = (size, len(rows))
                flat.append(rows)
                size += len(rows)
            table[i, k] = torch.tensor(where[key])
    flat, table = torch.from_numpy(np.concatenate(flat)).to(dev), table.to(dev)
    # all_plus: the first slots of a batch hold judge pairs, as many as plain pooling gives on average
    n_extra = torch.tensor([0 if e is None else round(batch * len(e) / (len(e) + sum(map(len, p)))) for e, p in zip(extra, pools)], device=dev)
    seeds = sorted({r.seed for r in runs})
    U, Z = (torch.stack([bank.draws(s, steps, batch)[i] for s in seeds], 1) for i in (0, 1))
    which = torch.tensor([seeds.index(r.seed) for r in runs], device=dev)
    is_random = torch.tensor([r.method == "random" for r in runs], device=dev)
    judged = [i for i, r in enumerate(runs) if r.method.startswith("tgp")]

    def judge_set(lists):
        """Rows used by any run and a [runs, rows] matrix of weights: domains count equally, pairs equally within a domain."""
        rows = np.unique(np.concatenate([x for l in lists for x in l]))
        M = torch.zeros(len(lists), len(rows))
        for a, l in enumerate(lists):
            for x in l:
                M[a, np.searchsorted(rows, x)] = 1 / (len(l) * len(x))
        return bank.X[torch.from_numpy(rows).to(dev)], M.to(dev)
    if judged:
        jt = torch.tensor(judged, device=dev)
        XJ, MJ = judge_set([D.judge(runs[i].method, runs[i].target, runs[i].seed) for i in judged])
        if check_at:
            XT, MT = judge_set([[bank.target_rows(runs[i].target, "train", test=False)] for i in judged])
    W, skipped, slot = torch.zeros(R, bank.X.shape[1], device=dev), torch.zeros(R, device=dev), torch.arange(batch, device=dev)[None]
    agree = torch.full((R, len(check_at)), float("nan"))
    seen = [[] for _ in check_at]
    for t in range(steps):
        k = torch.where(slot < n_extra[:, None], K, (slot + t) % K)
        start, length = table.gather(1, k[..., None].expand(-1, -1, 2)).unbind(-1)
        rows = flat[start + (U[t, which] * length).long().clamp(max=length - 1)]
        d = bank.X[rows] * scale[:, None]
        res = torch.sigmoid(-torch.bmm(d, W[..., None])[..., 0])
        score = Z[t, which].clone()

        def useful(X, M):
            """(gradient of each batch pair) . (mean gradient of the judge pairs)"""
            G = ((torch.sigmoid(-((W[jt] * scale[jt]) @ X.T)) * M) @ X) * scale[jt]
            return res[jt] * torch.bmm(d[jt], G[..., None])[..., 0]
        if judged:
            score[jt] = useful(XJ, MJ)
            for c, at in enumerate(check_at):
                if at <= t < at + CHECK_STEPS:
                    seen[c].append(spearman(score[jt], useful(XT, MT)).cpu())
        weighted = is_random.clone()
        if judged:
            weighted[jt] = True
        pos = score.clamp_min(0)
        mean = pos.mean(1, keepdim=True)
        w = torch.where(weighted[:, None], torch.where(mean > 0, pos / mean.clamp_min(1e-30), torch.zeros_like(pos)), torch.ones_like(pos))
        skipped += weighted & (mean[:, 0] <= 0)
        grad = -torch.bmm((w * res)[:, None], d)[:, 0] / batch + WEIGHT_DECAY * W
        W -= lr * (1 - t / steps) * grad
    if not torch.isfinite(W).all():
        raise RuntimeError("training diverged")
    for c, x in enumerate(seen):
        if x:
            agree[judged, c] = torch.stack(x).mean(0)
    return W * scale, skipped, agree


def spearman(a, b):
    """Rank correlation of every row of a with the same row of b; ties (one pair drawn twice in a batch) share their mean rank."""
    ra, rb = (((x[:, :, None] > x[:, None, :]).sum(2) + (x[:, :, None] >= x[:, None, :]).sum(2)).double() for x in (a, b))
    ra, rb = ra - ra.mean(1, keepdim=True), rb - rb.mean(1, keepdim=True)
    return ((ra * rb).sum(1) / (ra.norm(dim=1) * rb.norm(dim=1))).float()


def source_accuracy(D, target, w):
    """Mean accuracy on the held-out pairs of the 5 sources. Neither the target nor a judge subreddit is used."""
    b = D.bank
    return float(np.mean([core.correct(b, w[None], np.flatnonzero((b.dom == d) & (b.split == "heldout"))).mean().item() for d in D.sources(target)]))


def part(D, seed, target, steps, size):
    """All 11 methods for one seed and target."""
    def chunks(_, runs, steps, size):
        for i in range(0, len(runs), size):
            W, skipped, _a = train(D, runs[i:i + size], steps)
            yield from zip(runs[i:i + size], W, skipped.tolist())
    best = tune(None, {m: (lambda lr, m=m: JRun(m, target, lr, seed)) for m in METHODS}, steps, size, evaluate=lambda _, r, w: source_accuracy(D, target, w), chunks=chunks)
    runs = [best[m][2] for m in METHODS]
    at = tuple(a for a in CHECK_AT if a + CHECK_STEPS <= steps) or (0,)
    W, _, agree = train(D, runs, steps, check_at=at)  # the chosen runs once more, now with the agreement logged
    again = max((W[i] - best[m][3]).abs().max().item() / best[m][3].abs().max().item() for i, m in enumerate(METHODS))
    test = D.bank.target_rows(target, "train", test=True)
    acc = 100 * core.correct(D.bank, torch.stack([best[m][3] for m in METHODS]), test).mean(1).cpu()
    return {"seed": seed, "target": D.names[target], "judge_order": [D.names[d] for d in D.order(seed)], "n_judge": D.n, "n_test": len(test), "check_at": at,
            "repeat_difference": again, "gpu": torch.cuda.get_device_name(D.bank.device) if str(D.bank.device).startswith("cuda") else "cpu", "steps": steps,
            "methods": {m: {"acc": acc[i].item(), "lr": best[m][1], "source_val": 100 * best[m][0], "at_edge": bool(best[m][5]), "skipped_steps": int(best[m][4]),
                            "agreement": None if agree[i].isnan().any() else agree[i].tolist()} for i, m in enumerate(METHODS)}}


def run(path, out, device, shard, steps, size, stop_at, parts=None):
    os.makedirs(out, exist_ok=True)
    D = Data(torch.load(path, weights_only=False), device)
    todo = [(s, t) for s in SEEDS for t in D.targets][:parts]
    i, n = map(int, shard.split("/"))
    todo = [(s, t) for s, t in todo[i::n] if not os.path.exists(os.path.join(out, f"seed{s}_{D.names[t]}.json"))]
    print(f"job C: {len(todo)} parts to do in this process; judges {[D.names[d] for d in D.judges]}, N = {D.n}", flush=True)
    longest = 0
    for s, t in todo:
        if time.time() + 1.5 * longest > stop_at:
            print("time limit: stopping", flush=True)
            return
        t0 = time.time()
        r = part(D, s, t, steps, size)
        p = os.path.join(out, f"seed{s}_{D.names[t]}.json")
        with open(p + ".tmp", "w") as f:
            json.dump(r, f, indent=1)
        os.replace(p + ".tmp", p)
        longest = max(longest, time.time() - t0)
        print(f"seed {s} {D.names[t]}: {time.time() - t0:.0f} s", flush=True)


def summary(out):
    parts = []
    for p in sorted(os.listdir(out) if os.path.isdir(out) else []):
        if p.startswith("seed") and p.endswith(".json"):
            with open(os.path.join(out, p)) as f:
                parts.append(json.load(f))
    gpus = sorted({p["gpu"] for p in parts})
    print(f"JOB C: {len(parts)} of 30 parts, {sum(len(p['methods']) for p in parts)} of 330 tuned runs. GPU: {', '.join(gpus)}" + ("  <-- WARNING: mixed GPUs" if len(gpus) > 1 else ""))
    if not parts:
        return
    df = pd.DataFrame([{"seed": p["seed"], "target": p["target"], "method": m, **v, "mean_agreement": np.mean(v["agreement"]) if v["agreement"] else np.nan}
                       for p in parts for m, v in p["methods"].items()])
    acc, agr = (df.pivot_table(index="method", columns="target", values=c).reindex(METHODS) for c in ("acc", "mean_agreement"))  # seeds first; targets are the samples
    print(f"N = {parts[0]['n_judge']} judge pairs; rates still at an edge: {int(df.at_edge.sum())} of {len(df)}; largest relative difference on repeating a run: {max(p['repeat_difference'] for p in parts):.1e}")
    print("\naccuracy on the other target half, %\n" + acc.assign(average=acc.mean(1)).round(2).to_string())
    print("\nagreement with the true usefulness, mean of the 5 checkpoints\n" + agr.dropna(how="all").assign(average=agr.mean(1)).round(3).to_string())
    at = parts[0]["check_at"]
    print("\nagreement by step\n" + f"{'':<16}" + "".join(f"{a:>8}" for a in at))
    for m in METHODS[:5]:
        x = np.mean([p["methods"][m]["agreement"] for p in parts], 0)
        print(f"{m:<16}" + "".join(f"{v:>8.3f}" for v in x))

    def line(label, d, unit):
        d = d.dropna().values
        half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5 if len(d) > 1 else float("nan")
        print(f"  {label:<44} {d.mean():+.3f} [{d.mean() - half:+.3f}, {d.mean() + half:+.3f}]" if unit == "rho" else f"  {label:<44} {d.mean():+.2f} [{d.mean() - half:+.2f}, {d.mean() + half:+.2f}]")
        return d.mean() - half > 0
    print("\nMAIN COMPARISONS, 95% t-interval over targets")
    a = line("1 agreement: tgp_unseen_8 - tgp_unseen_1", agr.loc["tgp_unseen_8"] - agr.loc["tgp_unseen_1"], "rho")
    b = line("2 accuracy: tgp_unseen_8 - random", acc.loc["tgp_unseen_8"] - acc.loc["random"], "pp")
    c = line("3 accuracy: tgp_unseen_8 - all_plus_8", acc.loc["tgp_unseen_8"] - acc.loc["all_plus_8"], "pp")
    print("other comparisons")
    for x, y in [(f"tgp_unseen_{k}", "random") for k in KS[:-1]] + [(f"tgp_unseen_{k}", f"all_plus_{k}") for k in KS[:-1]] + [
            ("tgp_unseen_8", "tgp_unseen_1"), ("tgp_unseen_8", "tgp_trained"), ("tgp_trained", "random"), ("tgp_unseen_8", "all"), ("all_plus_8", "all"), ("random", "all")]:
        line(f"accuracy: {x} - {y}", acc.loc[x] - acc.loc[y], "pp")
    if len(parts) < 30:
        print("\nVERDICT: incomplete")
        return
    print(f"\nVERDICT 1: more judge subreddits {'raise' if a else 'do not clearly raise'} the agreement"
          + "\nVERDICT 2: " + ("the judge works and beats plain training on the extra subreddits" if b and c else
                               "the judge works, but training on the extra subreddits is at least as good" if b else "8 unseen judges do not clearly beat random weights"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["prepare", "run", "summary"])
    ap.add_argument("--data", default="data/shp14.pt")
    ap.add_argument("--out", default="results/dec26/C")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--steps", type=int, default=STEPS, help="only for smoke tests")
    ap.add_argument("--parts", type=int, default=None, help="only for smoke tests: the first parts only")
    ap.add_argument("--size", type=int, default=80, help="runs trained together")
    ap.add_argument("--stop_at", type=float, default=float("inf"), help="unix time: start no part that would end after this")
    a = ap.parse_args()
    if a.what == "prepare":
        prepare(a.out, a.device)
    elif a.what == "summary":
        summary(a.out)
    else:
        run(a.data, a.out, a.device, a.shard, a.steps, a.size, a.stop_at, a.parts)
