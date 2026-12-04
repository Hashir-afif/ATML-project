"""Diagnostic: how reproducible is the transfer-utility score?

Trains a model with plain SupCon for a few hundred steps, then for fixed candidate pairs scores
utility against two *independent* probe batches from the same probe domain and reports their
rank correlation, for several probe batch sizes. Low correlation = the per-pair weights are
mostly noise from probe sampling (the proposal's stated main risk).

    python scripts/utility_noise.py --target sketch
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from tgp.data import FeatureBank, roles  # noqa: E402
from tgp.losses import pair_losses, select_hard_pairs  # noqa: E402
from tgp.model import AdapterNet  # noqa: E402
from tgp.utility import pair_utilities, probe_gradient  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--target", default="sketch")
ap.add_argument("--warmup", type=int, default=500)
ap.add_argument("--trials", type=int, default=30)
args = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
gen = torch.Generator(device=dev).manual_seed(0)
bank = FeatureBank("data/pacs_resnet18_feats.pt", args.target, dev)
model = AdapterNet().to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
B, tau = 32, 0.1

for step in range(args.warmup):  # plain SupCon warmup so the model is mid-training
    a, b, c = roles(step, bank.sources)
    _, xa, ya = bank.sample(a, B, gen)
    _, xb, yb = bank.sample(b, B, gen)
    _, xc, yc = bank.sample(c, B, gen)
    x, y = torch.cat([xa, xb, xc]), torch.cat([ya, yb, yc])
    dom = torch.tensor([a] * B + [b] * B + [c] * B, device=dev)
    h, logits = model(x)
    z = F.normalize(model.proj(h[:2 * B]), dim=1)
    pairs, _ = select_hard_pairs(z, y[:2 * B], dom[:2 * B], a, b, 64)
    loss = F.cross_entropy(logits, y) + 0.5 * pair_losses(z, pairs, tau).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()

print(f"target={args.target}: rank corr of utilities from two independent probe batches")
for probe_bs in [32, 128, 512]:
    rhos, sign_agree = [], []
    for t in range(args.trials):
        a, b, c = roles(t, bank.sources)
        _, xa, ya = bank.sample(a, B, gen)
        _, xb, yb = bank.sample(b, B, gen)
        x, y = torch.cat([xa, xb]), torch.cat([ya, yb])
        dom = torch.tensor([a] * B + [b] * B, device=dev)
        with torch.no_grad():
            z = F.normalize(model.proj(model.adapter(x)), dim=1)
        pairs, _ = select_hard_pairs(z, y, dom, a, b, 64)
        if len(pairs) < 5:
            continue
        us = []
        for _ in range(2):
            _, xp, yp = bank.sample(c, probe_bs, gen)
            us.append(pair_utilities(model, x, pairs, probe_gradient(model, xp, yp), tau).cpu().numpy())
        rhos.append(spearmanr(us[0], us[1]).statistic)
        sign_agree.append(((us[0] > 0) == (us[1] > 0)).mean())
    print(f"  probe batch {probe_bs:4d}: spearman={np.nanmean(rhos):.3f}  sign agreement={np.mean(sign_agree):.3f}")
