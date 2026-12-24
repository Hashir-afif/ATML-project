"""Is transfer utility really about transfer? Analysis only: target labels are used, never for training.

For each target T and each source C, train on the other two sources (A, B) and never on C. At several
checkpoints, rank the same hard A-B pairs by each signal and compare with the oracle: the pair's utility on
the whole target domain.

  unseen_domain   probe from C, a domain the model never trains on
  unseen_same     probe from images of A and B that were reserved and never trained on
  trained_same    probe from images of A and B that the model does train on (as in the current code)
  hardness        1 - cosine similarity

unseen_domain > unseen_same    : the signal is transfer-specific
unseen_same   > trained_same   : probing training images was hiding the signal

Example:  python scripts/unseen_domain_study.py            (36 short runs on cached features)
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tgp.data import DOMAINS, FeatureBank, reserve_probe_images  # noqa: E402
from tgp.losses import pair_losses, select_hard_pairs  # noqa: E402
from tgp.model import AdapterNet  # noqa: E402
from tgp.utility import pair_utilities, probe_gradient  # noqa: E402

SIGNALS = ["unseen_domain", "unseen_same", "trained_same", "hardness"]


def run(args, target, probe_domain, seed):
    dev = args.device
    torch.manual_seed(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)
    eval_gen = torch.Generator(device=dev).manual_seed(seed + 10_000)  # scoring never alters training
    bank = FeatureBank(args.features, target, dev)
    reserved = reserve_probe_images(bank, args.holdout)
    a, b = [d for d in bank.sources if d != probe_domain]
    model = AdapterNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    B, checkpoints, rows = 32, set(args.checkpoints), []

    def batch(g):
        parts = [bank.sample(d, B, g) for d in (a, b)]
        x, y = torch.cat([p[1] for p in parts]), torch.cat([p[2] for p in parts])
        dom = torch.tensor([a] * B + [b] * B, device=dev)
        h = model.adapter(x)
        z = F.normalize(model.proj(h), dim=1)
        pairs, sim = select_hard_pairs(z, y, dom, a, b, 64)
        return x, y, h, z, pairs, sim, (y if args.denominator == "neg" else None)

    def probe(kind):
        n = args.probe_size
        if kind == "unseen_domain":
            _, x, y = bank.sample(probe_domain, n, eval_gen, pool=reserved[probe_domain])
            return x, y
        pools = reserved if kind == "unseen_same" else bank.train_idx
        parts = [bank.sample(d, n // 2, eval_gen, pool=pools[d]) for d in (a, b)]
        return torch.cat([p[1] for p in parts]), torch.cat([p[2] for p in parts])

    for step in range(1, args.steps + 1):
        x, y, h, z, pairs, _, y_den = batch(gen)
        loss = F.cross_entropy(model.classifier(h), y)
        if len(pairs):
            loss = loss + args.lam * pair_losses(z, pairs, args.tau, y_den).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

        if step in checkpoints:
            g_oracle = probe_gradient(model, *bank.eval_set("test"))
            acc = defaultdict(list)
            for _ in range(args.batches):
                x, y, _, _, pairs, sim, y_den = batch(eval_gen)
                if len(pairs) < 8:
                    continue
                oracle = pair_utilities(model, x, pairs, g_oracle, args.tau, y_den).cpu().numpy()
                for s in SIGNALS:
                    if s == "hardness":
                        score = (1 - sim).cpu().numpy()
                    else:
                        g = probe_gradient(model, *probe(s))
                        score = pair_utilities(model, x, pairs, g, args.tau, y_den).cpu().numpy()
                    acc[s].append(spearmanr(score, oracle).statistic)
            for s in SIGNALS:
                rows.append(dict(target=target, probe_domain=DOMAINS[probe_domain], seed=seed, step=step,
                                 signal=s, rho=float(np.nanmean(acc[s]))))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/pacs_resnet18_feats.pt")
    ap.add_argument("--targets", nargs="+", default=DOMAINS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--checkpoints", nargs="+", type=int, default=[100, 500, 1000, 1500, 2000, 3000])
    ap.add_argument("--batches", type=int, default=30, help="scored batches per checkpoint")
    ap.add_argument("--probe_size", type=int, default=128)
    ap.add_argument("--holdout", type=float, default=0.2)
    ap.add_argument("--lam", type=float, default=0.25)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--denominator", choices=["all", "neg"], default="all")
    ap.add_argument("--out", default="results/unseen_domain_study.csv")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    rows = []
    for t in args.targets:
        for c in [d for d in range(len(DOMAINS)) if DOMAINS[d] != t]:
            for seed in args.seeds:
                rows += run(args, t, c, seed)
                print(f"done target={t} unseen={DOMAINS[c]} seed={seed}", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("\nMean Spearman correlation with the target oracle")
    print("step  " + "".join(f"{s:>15}" for s in SIGNALS))
    for step in sorted({r["step"] for r in rows}):
        print(f"{step:<6}" + "".join(
            f"{np.mean([r['rho'] for r in rows if r['step'] == step and r['signal'] == s]):>15.3f}" for s in SIGNALS))


if __name__ == "__main__":
    main()
