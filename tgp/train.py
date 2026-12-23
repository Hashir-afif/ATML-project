"""Train one (method, target domain, seed) run on cached PACS features.

Methods (all see identical batches: B samples from each of the three source domains per step):
  erm             cross-entropy only
  supcon          + uniform-weighted SupCon on hard cross-domain positive pairs
  supcon_hard     + hardness-weighted (1 - cosine sim) SupCon on the same pairs
  pcl             + proxy-based contrastive loss (Yao et al. 2022)
  tgp             + SupCon weighted by transfer utility against the rotating probe domain
  tgp_shuffled    ablation: TGP weights randomly permuted across pairs
  tgp_samedomain  ablation: probe batch drawn from pair domain A (disjoint samples) instead of C
  l2rw            baseline: pair-level Learning to Reweight (Ren et al. 2018) -- probe is a mixed batch
                  from all three source domains (no cross-domain transfer), weights relu(u) / mean, no floor/clip

Each step the source roles rotate: domains (A, B) supply cross-domain pairs and C is the probe.
The probe is part of source *training* data; selection uses only the source val split.

Example:
    python -m tgp.train --method tgp --target sketch --seed 0
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import DATASETS, DOMAINS, NUM_CLASSES, FeatureBank, roles
from .losses import bounded_weights, pair_losses, pcl_loss, select_hard_pairs
from .images import ImageBank
from .model import AdapterNet, ResNetBackbone
from .utility import pair_utilities, probe_gradient

METHODS = ["erm", "supcon", "supcon_hard", "pcl", "tgp", "tgp_shuffled", "tgp_samedomain", "l2rw"]
PAIR_METHODS = {"supcon", "supcon_hard", "tgp", "tgp_shuffled", "tgp_samedomain", "l2rw"}
TGP_METHODS = {"tgp", "tgp_shuffled", "tgp_samedomain", "l2rw"}  # methods that score pairs by utility


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=METHODS, required=True)
    ap.add_argument("--dataset", choices=list(DATASETS), default="pacs")
    ap.add_argument("--target", choices=[d for v in DATASETS.values() for d in v["domains"]], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--features", default="data/pacs_resnet18_feats.pt")
    ap.add_argument("--backbone", choices=["cached", "resnet18", "resnet50"], default="cached",
                    help="cached = frozen ResNet-18 features; otherwise fine-tune this ResNet on images")
    ap.add_argument("--finetune", choices=["all", "layer4"], default="all")
    ap.add_argument("--images", default=None, help="default data/<dataset>_images.pt")
    ap.add_argument("--backbone_lr", type=float, default=5e-5, help="backbone learning rate (DomainBed default)")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--tag", default="", help="optional suffix to separate hyperparameter sweeps")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch_per_domain", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--lam", type=float, default=0.5, help="contrastive loss weight")
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--max_pairs", type=int, default=64, help="cap on scored pairs per batch")
    ap.add_argument("--pair_mode", choices=["hard", "random"], default="hard")
    ap.add_argument("--floor", type=float, default=0.2, help="uniform floor in pair weights")
    ap.add_argument("--clip", type=float, default=3.0, help="clip on normalised positive score")
    ap.add_argument("--score_every", type=int, default=1, help="score pairs every k steps (uniform otherwise)")
    ap.add_argument("--probe_size", type=int, default=0,
                    help="probe batch size for utility scoring; 0 = reuse the domain-C training batch")
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--diag_every", type=int, default=10, help="store pair diagnostics every k steps")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args(argv)


@torch.no_grad()
def accuracy(model, bank, which, amp):
    model.eval()
    batches = bank.eval_batches(which) if hasattr(bank, "eval_batches") else [bank.eval_set(which)]
    correct = total = 0
    for x, y in batches:
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            _, logits = model(x)
        correct += (logits.argmax(1) == y).sum().item()
        total += len(y)
    model.train()
    return correct / total


def run_dir(args):
    name = args.method + (f"_{args.tag}" if args.tag else "")
    return os.path.join(args.out_dir, name, args.target, f"seed{args.seed}")


def train(args):
    out = run_dir(args)
    os.makedirs(out, exist_ok=True)
    dev = args.device
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    gen = torch.Generator(device=dev).manual_seed(args.seed)

    finetune = args.backbone != "cached"
    amp = finetune and str(dev).startswith("cuda")
    ds = DATASETS[args.dataset]
    assert args.target in ds["domains"], f"{args.target} is not a {args.dataset} domain"
    assert finetune or args.dataset == "pacs", "cached features exist only for PACS"
    if finetune:
        bank = ImageBank(args.images or f"data/{args.dataset}_images.pt", args.target, dev)
        model = AdapterNet(num_classes=ds["classes"], dropout=args.dropout,
                           backbone=ResNetBackbone(args.backbone, args.finetune)).to(dev)
        bb = [p for p in model.backbone.parameters() if p.requires_grad]
        heads = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
        groups = [{"params": heads, "lr": args.lr}, {"params": bb, "lr": args.backbone_lr}]
    else:
        bank = FeatureBank(args.features, args.target, dev)
        model = AdapterNet(num_classes=NUM_CLASSES, dropout=args.dropout).to(dev)
        groups = model.parameters()
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    B = args.batch_per_domain

    def backbone_feats(x, grad=True):
        """Backbone output in fp32 (identity for cached features)."""
        with torch.set_grad_enabled(grad and torch.is_grad_enabled()), \
                torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            return model.backbone(x).float()

    history, diag = [], {k: [] for k in ["step", "cls", "sim", "util", "weight"]}
    best = {"val": -1.0}
    t_step = t_score = 0.0
    n_scored = 0

    for step in range(args.steps):
        sync(dev)
        t0 = time.perf_counter()
        a, b, c = roles(step, bank.sources)
        ia, xa, ya = bank.sample(a, B, gen)
        _, xb, yb = bank.sample(b, B, gen)
        _, xc, yc = bank.sample(c, B, gen)
        x, y = torch.cat([xa, xb, xc]), torch.cat([ya, yb, yc])
        dom = torch.tensor([a] * B + [b] * B + [c] * B, device=dev)

        f = backbone_feats(x)
        h = model.adapter(f)
        logits = model.classifier(h)
        loss_cls = F.cross_entropy(logits, y)
        loss_con = torch.zeros((), device=dev)

        if args.method in PAIR_METHODS:
            n_ab = 2 * B
            z = F.normalize(model.proj(h[:n_ab]), dim=1)
            pairs, sim = select_hard_pairs(z, y[:n_ab], dom[:n_ab], a, b, args.max_pairs, args.pair_mode, gen)
            util = None
            if len(pairs) == 0:
                w = torch.ones(0, device=dev)
            elif args.method in TGP_METHODS and step % args.score_every == 0:
                sync(dev)
                ts = time.perf_counter()
                if args.method == "tgp_samedomain":
                    _, xp, yp = bank.sample(a, args.probe_size or B, gen, exclude=ia)
                elif args.method == "l2rw":
                    k = (args.probe_size or 3 * B) // 3
                    parts = [bank.sample(d, k, gen)[1:] for d in (a, b, c)]
                    xp, yp = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
                elif args.probe_size:
                    _, xp, yp = bank.sample(c, args.probe_size, gen)
                else:
                    xp, yp = xc, yc
                # utility is computed on the adapter only (proposal), with backbone features held fixed
                fp = f[n_ab:].detach() if xp is xc else backbone_feats(xp, grad=False)
                g_probe = probe_gradient(model, fp, yp)
                util = pair_utilities(model, f[:n_ab].detach(), pairs, g_probe, args.tau)
                if args.method == "l2rw":  # Ren et al.: keep only positive alignment, normalise, no floor/clip
                    pos = util.clamp(min=0)
                    w = pos / pos.mean() if pos.sum() > 0 else torch.zeros_like(pos)
                else:
                    w = bounded_weights(util, args.floor, args.clip)
                if args.method == "tgp_shuffled":
                    w = w[torch.randperm(len(w), generator=gen, device=dev)]
                sync(dev)
                t_score += time.perf_counter() - ts
                n_scored += 1
            elif args.method == "supcon_hard":
                w = bounded_weights(1 - sim, args.floor, args.clip)
            else:
                w = torch.ones(len(pairs), device=dev)
            if len(pairs):
                loss_con = (w.detach() * pair_losses(z, pairs, args.tau)).mean()

            if util is not None and step % args.diag_every == 0:
                diag["step"].append(np.full(len(pairs), step))
                diag["cls"].append(y[pairs[:, 0]].cpu().numpy())
                diag["sim"].append(sim.cpu().numpy())
                diag["util"].append(util.cpu().numpy())
                diag["weight"].append(w.cpu().numpy())

        elif args.method == "pcl":
            z = F.normalize(model.proj(h), dim=1)
            proxies = F.normalize(model.proxy_proj(model.classifier.weight), dim=1)
            loss_con = pcl_loss(z, proxies, y, args.tau)

        loss = loss_cls + args.lam * loss_con
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        sync(dev)
        t_step += time.perf_counter() - t0

        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            va, te = accuracy(model, bank, "val", amp), accuracy(model, bank, "test", amp)
            history.append({"step": step + 1, "val": va, "test": te,
                            "loss_cls": loss_cls.item(), "loss_con": loss_con.item()})
            if va > best["val"]:
                best = {"val": va, "test": te, "step": step + 1}

    result = {
        "config": vars(args),
        "best_val": best["val"], "test_at_best_val": best["test"], "best_step": best["step"],
        "final_val": history[-1]["val"], "final_test": history[-1]["test"],
        "ms_per_step": 1000 * t_step / args.steps,
        "ms_scoring_per_scored_step": 1000 * t_score / max(n_scored, 1),
        "history": history,
    }
    if diag["step"]:
        d = {k: np.concatenate(v) for k, v in diag.items()}
        np.savez_compressed(os.path.join(out, "diag.npz"), **d)
        result["diag_summary"] = summarize_diag(d)
    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump(result, f, indent=1)
    print(f"[{args.method}{'_' + args.tag if args.tag else ''} | {args.target} | seed {args.seed}] "
          f"val={best['val']:.4f} test@val={best['test']:.4f} (step {best['step']}) "
          f"final test={result['final_test']:.4f} {result['ms_per_step']:.2f} ms/step")
    return result


def summarize_diag(d):
    from scipy.stats import spearmanr
    rho = spearmanr(d["util"], 1 - d["sim"]).statistic if len(d["util"]) > 2 else float("nan")
    return {
        "n_pairs": int(len(d["util"])),
        "frac_positive_utility": float((d["util"] > 0).mean()),
        "spearman_utility_vs_hardness": float(rho),
        "weight_max_mean": float(d["weight"].max()),
    }


def sync(dev):
    if str(dev).startswith("cuda"):
        torch.cuda.synchronize()


if __name__ == "__main__":
    train(get_args())
