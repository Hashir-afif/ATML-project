"""Two free checks before any new run.

1. Existing runs: when was the selected checkpoint reached, how large did pair weights get, and how often
   was utility positive?
2. Same-class repulsion: in the current SupCon loss, how much of the push-away force lands on same-class images?

    python scripts/diagnostics.py --results results
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tgp.data import DOMAINS, FeatureBank, roles  # noqa: E402
from tgp.losses import log_prob_matrix, pair_losses, select_hard_pairs  # noqa: E402
from tgp.model import AdapterNet  # noqa: E402


def old_runs(root):
    groups = defaultdict(list)
    for p in glob.glob(os.path.join(root, "**", "result.json"), recursive=True):
        with open(p) as f:
            r = json.load(f)
        folder = os.path.relpath(os.path.dirname(os.path.dirname(os.path.dirname(p))), root)
        groups[folder].append(r)
    print(f"{'folder':<48}{'runs':>5}{'best_step/steps':>17}{'test@val':>10}{'final':>8}{'max w':>8}{'util>0':>8}")
    for k, rs in sorted(groups.items()):
        frac = np.median([r["best_step"] / r["config"]["steps"] for r in rs])
        ds = [r["diag_summary"] for r in rs if "diag_summary" in r]
        w = max((d.get("weight_max", d.get("weight_max_mean")) for d in ds), default=float("nan"))
        u = np.mean([d["frac_positive_utility"] for d in ds]) if ds else float("nan")
        print(f"{k:<48}{len(rs):>5}{frac:>17.2f}{100 * np.mean([r['test_at_best_val'] for r in rs]):>10.2f}"
              f"{100 * np.mean([r['final_test'] for r in rs]):>8.2f}{w:>8.1f}{u:>8.2f}")


def repulsion(features, dev, steps=(0, 100, 500, 1500, 2999), B=32, tau=0.1, lam=0.25):
    print("\nShare of the push-away force that lands on SAME-class images (should be 0)")
    print("target        " + "".join(f"step {s:<6}" for s in steps))
    for target in DOMAINS:
        bank = FeatureBank(features, target, dev)
        torch.manual_seed(0)
        gen = torch.Generator(device=dev).manual_seed(0)
        model = AdapterNet().to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 3000)
        out = []
        for step in range(max(steps) + 1):
            a, b, c = roles(step, bank.sources)
            parts = [bank.sample(d, B, gen) for d in (a, b, c)]
            x, y = torch.cat([p[1] for p in parts]), torch.cat([p[2] for p in parts])
            dom = torch.tensor([a] * B + [b] * B + [c] * B, device=dev)
            h = model.adapter(x)
            z, yab = F.normalize(model.proj(h[:2 * B]), dim=1), y[:2 * B]
            pairs, _ = select_hard_pairs(z, yab, dom[:2 * B], a, b, 64)
            if step in steps:
                i, j = pairs.T
                rows = torch.arange(len(i), device=dev)
                q = log_prob_matrix(z.detach(), tau).exp()[i]
                q[rows, j] = 0
                same = yab[i][:, None] == yab[None, :]
                out.append((q * same).sum().item() / q.sum().item())
            loss = F.cross_entropy(model.classifier(h), y) + lam * pair_losses(z, pairs, tau).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        print(f"{target:<14}" + "".join(f"{v:<11.2f}" for v in out), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--features", default="data/pacs_resnet18_feats.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    old_runs(args.results)
    repulsion(args.features, args.device)
