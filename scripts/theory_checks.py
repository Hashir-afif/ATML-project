"""Check Theorems 3 and 5 of docs/theory/tgp_theory.pdf on real PACS features.

    python scripts/theory_checks.py             4 targets x 3 seeds -> results/theory/checks.csv

Trains ERM and a mixed-judge method (each pair weighted by its utility for the pooled source loss, floor 0, no fallback) from the
same initial weights and batches. At checkpoints it computes exact full-data gradients on the adapter and reports:

  cancel      |c1 + c2 + c3| / (|c1| + |c2| + |c3|) for the three source domains' gradients. 1 = they agree, 0 = they cancel.
  grad_F      size of the pooled source gradient
  judge_gap   size of (judge gradient - pooled gradient), for a judge made of reserved source images
  agree       share of target images on which the method and ERM predict the same class
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tgp.data import DOMAINS, FeatureBank, reserve_probe_images, roles  # noqa: E402
from tgp.losses import pair_losses, select_hard_pairs  # noqa: E402
from tgp.model import AdapterNet  # noqa: E402
from tgp.utility import pair_utilities, probe_gradient  # noqa: E402


def flat(g):
    return torch.cat([v.reshape(-1) for v in g.values()])


def domain_grads(model, bank, idx):
    return {d: probe_gradient(model, bank.clean[i], bank.labels[i]) for d, i in idx.items()}


def mean_grad(gs):
    gs = list(gs.values())
    return {k: sum(g[k] for g in gs) / len(gs) for k in gs[0]}


def fit(bank, reserved, seed, lam, args):
    """lam = 0 is ERM. Yields (step, model) at the checkpoints."""
    dev, B = args.device, 32
    torch.manual_seed(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)
    model = AdapterNet().to(dev)
    # no weight decay: the theorems assume that the judge sees the whole training objective
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    for step in range(1, args.steps + 1):
        a, b, c = roles(step, bank.sources)
        parts = [bank.sample(d, B, gen) for d in (a, b, c)]
        x, y = torch.cat([p[1] for p in parts]), torch.cat([p[2] for p in parts])
        h = model.adapter(x)
        loss = F.cross_entropy(model.classifier(h), y)
        if lam:
            z, yab = F.normalize(model.proj(h[:2 * B]), dim=1), y[:2 * B]
            dom = torch.tensor([a] * B + [b] * B, device=dev)
            pairs, _ = select_hard_pairs(z, yab, dom, a, b, 64)
            if len(pairs):
                judge = mean_grad(domain_grads(model, bank, bank.train_idx))  # exact pooled source gradient
                pos = pair_utilities(model, x[:2 * B], pairs, judge, 0.1, yab).clamp(min=0)
                if pos.sum() > 0:
                    loss = loss + lam * ((pos / pos.mean()) * pair_losses(z, pairs, 0.1, yab)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step in args.checkpoints:
            yield step, model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="data/pacs_resnet18_feats.pt")
    ap.add_argument("--targets", nargs="+", default=DOMAINS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[10, 11, 12])
    ap.add_argument("--lams", nargs="+", type=float, default=[0.03, 1.0])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--checkpoints", nargs="+", type=int, default=[100, 500, 1000, 2000, 3000])
    ap.add_argument("--out", default="results/theory/checks.csv")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    rows = []
    for target in args.targets:
        for seed in args.seeds:
            bank = FeatureBank(args.features, target, args.device)
            reserved = reserve_probe_images(bank, 0.2)
            x_t, y_t = bank.eval_set("test")
            erm_pred = {}
            for name, lam in [("erm", 0.0), ("erm_other_seed", 0.0)] + [(f"mixed_lam{v}", v) for v in args.lams]:
                run_seed = seed + 1000 if name == "erm_other_seed" else seed
                for step, model in fit(bank, reserved, run_seed, lam, args):
                    c = domain_grads(model, bank, bank.train_idx)
                    g_f, v = flat(mean_grad(c)), {d: flat(g) for d, g in c.items()}
                    held = flat(mean_grad(domain_grads(model, bank, reserved)))
                    with torch.no_grad():
                        pred = model(x_t)[1].argmax(1)
                    if name == "erm":
                        erm_pred[step] = pred
                    rows.append(dict(target=target, seed=seed, method=name, step=step,
                                     cancel=(sum(v.values()).norm() / sum(g.norm() for g in v.values())).item(),
                                     grad_F=g_f.norm().item(), judge_gap=(held - g_f).norm().item(),
                                     agree=100 * (pred == erm_pred[step]).float().mean().item(),
                                     target_acc=100 * (pred == y_t).float().mean().item()))
            print(f"done target={target} seed={seed}", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nMean over targets and seeds\n{'method':<18}{'step':>6}{'cancel':>9}{'grad_F':>10}{'judge_gap':>11}"
          f"{'agree %':>9}{'target acc':>12}")
    for name in dict.fromkeys(r["method"] for r in rows):
        for step in sorted({r["step"] for r in rows}):
            x = [r for r in rows if r["method"] == name and r["step"] == step]
            m = {k: np.mean([r[k] for r in x]) for k in ("cancel", "grad_F", "judge_gap", "agree", "target_acc")}
            print(f"{name:<18}{step:>6}{m['cancel']:>9.3f}{m['grad_F']:>10.4f}{m['judge_gap']:>11.4f}{m['agree']:>9.1f}"
                  f"{m['target_acc']:>12.2f}")


if __name__ == "__main__":
    main()
