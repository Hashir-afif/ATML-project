"""Oracle study: does source-probe utility predict utility on the unseen target domain?

ANALYSIS ONLY -- target labels are used to measure, never to train. For a reference model (plain
SupCon, lambda 0.25) at several points in training, we take batches of hard cross-domain pairs
(domains A, B) and compute each pair's exact contrastive-loss gradient on the adapter. Every pair
is then scored by several signals and compared with the ORACLE: the gradient dot product with the
classification loss on the *entire* held-out target domain (clean views).

Signals (higher = "more useful pair"):
  tgp_p128      utility vs a 128-sample probe from the third source domain C (what TGP trains with)
  tgp_fullC     utility vs all training images of C (TGP's signal without probe-sampling noise)
  cos_fullC     tgp_fullC / ||pair gradient|| (cosine form; removes gradient-norm effects)
  samedomain    utility vs all training images of A (same-domain probe ablation)
  mixed_src     utility vs all training images of A, B, C (pair-level Learning-to-Reweight style)
  hardness      1 - cosine similarity of the pair (what distance-based weighting uses)
  random        random scores (sanity check, should give ~0)

Per batch we record the Spearman correlation of each signal with the oracle, and "precision": of the
top 25% of pairs by the signal, the fraction whose oracle utility is positive (vs base rate).

    python scripts/oracle_study.py                 # 4 targets x 3 seeds -> results/oracle/
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from tgp.system import keep_awake  # noqa: E402
from tgp.data import DOMAINS, FeatureBank, roles  # noqa: E402
from tgp.losses import pair_losses, select_hard_pairs  # noqa: E402
from tgp.model import AdapterNet  # noqa: E402

SIGNALS = ["tgp_p128", "tgp_fullC", "cos_fullC", "samedomain", "mixed_src", "hardness", "random"]


def flat_grad(loss, params, **kw):
    return torch.cat([g.reshape(-1) for g in torch.autograd.grad(loss, params, **kw)])


def probe_grad(model, params, x, y, chunk=2048):
    """Gradient of mean CE over (possibly large) x, accumulated in chunks."""
    g = 0
    for s in range(0, len(x), chunk):
        logits = model.classifier(model.adapter(x[s:s + chunk]))
        g = g + flat_grad(F.cross_entropy(logits, y[s:s + chunk], reduction="sum"), params)
    return g / len(x)


def pair_grads(model, params, x, pairs, tau):
    """Exact per-pair contrastive-loss gradients, [P, n_params]."""
    z = F.normalize(model.proj(model.adapter(x)), dim=1)
    losses = pair_losses(z, pairs, tau)
    return torch.stack([flat_grad(losses[p], params, retain_graph=True) for p in range(len(pairs))])


def train_reference(bank, seed, checkpoints, lam=0.25, tau=0.1, B=32, lr=1e-3):
    """Plain SupCon training (the setting the method plugs into); yields the model at checkpoints."""
    dev = bank.device
    torch.manual_seed(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)
    model = AdapterNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = max(checkpoints)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for step in range(steps + 1):
        if step in checkpoints:
            yield step, model, gen
        if step == steps:
            break
        a, b, c = roles(step, bank.sources)
        _, xa, ya = bank.sample(a, B, gen)
        _, xb, yb = bank.sample(b, B, gen)
        _, xc, yc = bank.sample(c, B, gen)
        x, y = torch.cat([xa, xb, xc]), torch.cat([ya, yb, yc])
        dom = torch.tensor([a] * B + [b] * B + [c] * B, device=dev)
        h, logits = model(x)
        z = F.normalize(model.proj(h[:2 * B]), dim=1)
        pairs, _ = select_hard_pairs(z, y[:2 * B], dom[:2 * B], a, b, 64)
        loss = F.cross_entropy(logits, y) + lam * pair_losses(z, pairs, tau).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()


def all_train(bank, d):
    """Every training image of domain d, one random augmented view each (fixed per call)."""
    idx = bank.train_idx[d]
    views = torch.randint(bank.num_views, (len(idx),), device=bank.device)
    return bank.aug[idx, views], bank.labels[idx]


def study(bank, seed, checkpoints, batches, tau=0.1, B=32):
    rows = []
    dev = bank.device
    x_tgt, y_tgt = bank.eval_set("test")
    for step, model, gen in train_reference(bank, seed, checkpoints):
        model.eval()
        params = list(model.adapter.parameters())
        g_oracle = probe_grad(model, params, x_tgt, y_tgt)
        full = {d: probe_grad(model, params, *all_train(bank, d)) for d in bank.sources}
        n_src = {d: len(bank.train_idx[d]) for d in bank.sources}
        g_mixed = sum(full[d] * n_src[d] for d in bank.sources) / sum(n_src.values())
        for k in range(batches):
            a, b, c = roles(k, bank.sources)
            _, xa, ya = bank.sample(a, B, gen)
            _, xb, yb = bank.sample(b, B, gen)
            x, y = torch.cat([xa, xb]), torch.cat([ya, yb])
            dom = torch.tensor([a] * B + [b] * B, device=dev)
            with torch.no_grad():
                z = F.normalize(model.proj(model.adapter(x)), dim=1)
            pairs, sim = select_hard_pairs(z, y, dom, a, b, 64)
            if len(pairs) < 8:
                continue
            G = pair_grads(model, params, x, pairs, tau)  # [P, n_params]
            _, xp, yp = bank.sample(c, 128, gen)
            oracle = (G @ g_oracle).cpu().numpy()
            sig = {
                "tgp_p128": G @ probe_grad(model, params, xp, yp),
                "tgp_fullC": G @ full[c],
                "cos_fullC": (G @ full[c]) / G.norm(dim=1).clamp_min(1e-12),
                "samedomain": G @ full[a],
                "mixed_src": G @ g_mixed,
                "hardness": 1 - sim,
                "random": torch.rand(len(pairs), device=dev),
            }
            row = {"target": DOMAINS[bank.target], "seed": seed, "step": step, "probe": DOMAINS[c],
                   "pair": f"{DOMAINS[a]}-{DOMAINS[b]}", "n_pairs": len(pairs),
                   "oracle_frac_pos": float((oracle > 0).mean())}
            top = max(1, len(pairs) // 4)
            for name, s in sig.items():
                s = s.detach().cpu().numpy()
                row[f"rho_{name}"] = spearmanr(s, oracle).statistic
                row[f"prec_{name}"] = float((oracle[np.argsort(-s)[:top]] > 0).mean())
            rows.append(row)
        model.train()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=DOMAINS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--checkpoints", nargs="+", type=int, default=[100, 500, 1500, 3000])
    ap.add_argument("--batches", type=int, default=30, help="pair batches scored per checkpoint")
    ap.add_argument("--out", default="results/oracle")
    args = ap.parse_args()
    keep_awake()
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    rows = []
    for target in args.targets:
        bank = FeatureBank("data/pacs_resnet18_feats.pt", target, dev)
        for seed in args.seeds:
            rows += study(bank, seed, set(args.checkpoints), args.batches)
            print(f"done target={target} seed={seed}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "oracle_rows.csv"), index=False)

    rho = [f"rho_{s}" for s in SIGNALS]
    prec = [f"prec_{s}" for s in SIGNALS]
    pd.set_option("display.width", 250)
    lines = []

    def show(title, table):
        lines.append(f"\n== {title} ==\n{table.round(3).to_string()}")

    # seed-level means first, then mean/std over seeds, so std reflects training randomness
    per_seed = df.groupby("seed")[rho + prec + ["oracle_frac_pos"]].mean()
    overall = pd.DataFrame({"mean": per_seed.mean(), "std_over_seeds": per_seed.std()})
    show("Overall: Spearman with oracle (rho_*) and top-25% precision (prec_*); base rate = oracle_frac_pos",
         overall)
    show("Spearman with oracle, by held-out target", df.groupby("target")[rho].mean())
    show("Spearman with oracle, by training step", df.groupby("step")[rho].mean())
    show("Spearman with oracle, by (target, probe domain)", df.groupby(["target", "probe"])[rho].mean())
    text = "".join(lines)
    print(text)
    with open(os.path.join(args.out, "summary.txt"), "w") as f:
        f.write(text)


if __name__ == "__main__":
    main()
