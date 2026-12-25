"""Train one (method, target domain, seed) run on cached PACS features.

Methods (B samples from each of the three source domains per step; batches are identical across methods only
with --fix_sampling):
  erm             cross-entropy only
  supcon          + uniform-weighted SupCon on hard cross-domain positive pairs
  supcon_hard     + hardness-weighted (1 - cosine sim) SupCon on the same pairs
  pcl             + proxy-based contrastive loss (Yao et al. 2022)
  tgp             + SupCon weighted by transfer utility against the rotating probe domain
  tgp_shuffled    ablation: TGP weights randomly permuted across pairs
  tgp_samedomain  ablation: probe batch drawn from pair domain A (disjoint samples) instead of C
  l2rw            baseline: pair-level Learning to Reweight (Ren et al. 2018) -- probe is a mixed batch
                  from all three source domains (no cross-domain transfer), weights relu(u) / mean, no floor/clip
  oracle          ANALYSIS ONLY: TGP with the probe taken from half of the target domain (needs --oracle_split)
  erm_target      ANALYSIS ONLY: ERM + lam * cross-entropy on that same labelled half, i.e. what its labels are worth when
                  used directly (needs --oracle_split)
  judge_ce        ANALYSIS ONLY: ERM + lam * cross-entropy on exactly the judge images TGP would use at that step

Each step the source roles rotate: domains (A, B) supply cross-domain pairs and C is the probe.
The probe is part of source *training* data; selection uses only the source val split.

Example:
    python -m tgp.train --method tgp --target sketch --seed 0
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import DATASETS, DOMAINS, NUM_CLASSES, FeatureBank, add_shortcut, reserve_probe_images, roles
from .losses import bounded_weights, corrupt_pairs, gated_weights, pair_losses, pcl_loss, select_hard_pairs
from .images import ImageBank
from .model import AdapterNet, ResNetBackbone
from .utility import pair_grad_norms, pair_utilities, probe_gradient

METHODS = ["erm", "supcon", "supcon_hard", "pcl", "tgp", "tgp_shuffled", "tgp_samedomain", "l2rw", "oracle", "erm_target", "judge_ce"]
PAIR_METHODS = {"supcon", "supcon_hard", "tgp", "tgp_shuffled", "tgp_samedomain", "l2rw", "oracle"}
TGP_METHODS = {"tgp", "tgp_shuffled", "tgp_samedomain", "l2rw", "oracle"}  # methods that score pairs by utility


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
    # Fixes below are off by default, so old commands reproduce old results.
    ap.add_argument("--fix_sampling", action="store_true",
                    help="same batches for every method, probe never overlaps the batch, balanced same-domain probe")
    ap.add_argument("--probe_holdout", type=float, default=0.0,
                    help="fraction of source training images reserved for probes; use the same value for ALL methods")
    ap.add_argument("--denominator", choices=["all", "neg"], default="all",
                    help="neg = do not repel same-class samples in the SupCon denominator (not used by PCL)")
    ap.add_argument("--gate", action="store_true", help="TGP: let total contrastive weight follow the utilities")
    # Theory tests (docs/theory). Off by default.
    ap.add_argument("--unit_utility", action="store_true",
                    help="divide each pair's utility by its gradient norm, so large gradients get no extra weight")
    ap.add_argument("--judge_noise", action="store_true",
                    help="replace the judge gradient by random noise: a judge with no information at all")
    ap.add_argument("--log_grad_norm", action="store_true",
                    help="record how strongly the pair weights follow the pair gradient norms")
    ap.add_argument("--judge_flip", type=float, default=0.0,
                    help="give this share of the reserved judge images a wrong label (nested over levels); training labels stay clean")
    ap.add_argument("--log_judge_loss", action="store_true", help="log the loss on the full reserved judge set, with its given and its true labels")
    ap.add_argument("--oracle_split", action="store_true",
                    help="ANALYSIS ONLY: hide half the target domain for the oracle and test on the other half")
    ap.add_argument("--oracle_mix", type=float, default=1.0,
                    help="oracle signal quality: 1 = true target utility, 0 = pure noise")
    ap.add_argument("--log_oracle_rho", action="store_true",
                    help="ANALYSIS ONLY: also log how well this method's scores agree with the target utility (frozen, needs "
                         "--oracle_split); training is unchanged")
    ap.add_argument("--shortcut", type=float, default=1.0,
                    help="fraction of each class kept outside its home domain (1 = normal data); use for ALL methods")
    ap.add_argument("--corrupt", type=float, default=0.0,
                    help="fraction of positive pairs whose partner is swapped for a wrong-class image")
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--diag_every", type=int, default=10, help="store pair diagnostics every k steps")
    ap.add_argument("--ema_decay", type=float, default=0.0,
                    help="also evaluate an exponential moving average of the weights (e.g. 0.999); 0 = off")
    ap.add_argument("--save_model", action="store_true",
                    help="save the final model (and EMA copy) to <run dir>/model.pt in fp16")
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


def flip_judge_labels(labels, pools, frac, num_classes, seed):
    """Wrong labels for exactly `frac` of every reserved pool. The images flipped at 20% are also flipped, to the same label, at 40%."""
    labels = labels.clone()
    for d, idx in pools.items():
        g = torch.Generator().manual_seed(seed + d)
        order, shift = torch.randperm(len(idx), generator=g), torch.randint(1, num_classes, (len(idx),), generator=g)
        k = order[:int(round(frac * len(idx)))].to(idx.device)
        labels[idx[k]] = (labels[idx[k]] + shift.to(idx.device)[k]) % num_classes
    return labels


@torch.no_grad()
def judge_losses(model, bank, idx, true_labels):
    model.eval()
    logits = model(bank.clean[idx])[1]
    model.train()
    return {"judge_loss": F.cross_entropy(logits, bank.labels[idx]).item(), "judge_loss_true": F.cross_entropy(logits, true_labels[idx]).item()}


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
    if args.probe_holdout and args.method in TGP_METHODS - {"oracle"} and not args.probe_size:
        raise ValueError("--probe_holdout needs --probe_size > 0")
    if args.shortcut < 1:
        add_shortcut(bank, args.shortcut)
    probe_pool = reserve_probe_images(bank, args.probe_holdout) if args.probe_holdout else {}
    if (args.judge_flip or args.log_judge_loss or args.method == "judge_ce") and not (args.probe_holdout and args.probe_size and not finetune):
        raise ValueError("judge-label tests need cached features, --probe_holdout and --probe_size")
    true_labels = bank.labels
    if args.judge_flip:  # only reserved images change, and those are never trained on or tested
        bank.labels = flip_judge_labels(bank.labels, probe_pool, args.judge_flip, ds["classes"], args.seed + 40_000)
    judge_idx = torch.cat(list(probe_pool.values())) if args.log_judge_loss else None
    # separate streams, so probe draws and weight shuffles cannot change later training batches
    probe_gen = torch.Generator(device=dev).manual_seed(args.seed + 10_000) if args.fix_sampling else gen
    perm_gen = torch.Generator(device=dev).manual_seed(args.seed + 20_000) if args.fix_sampling else gen
    corrupt_gen = torch.Generator(device=dev).manual_seed(args.seed + 30_000)
    probe_norm, oracle_rho, norm_rho = None, [], []
    if (args.method in ("oracle", "erm_target") or args.log_oracle_rho) and not args.oracle_split:
        raise ValueError("method 'oracle' / 'erm_target' and --log_oracle_rho need --oracle_split, so that it is never tested on its own probe images")
    if args.log_oracle_rho and finetune:
        raise ValueError("--log_oracle_rho is only implemented for cached features")
    if args.oracle_split:
        perm = torch.randperm(len(bank.test_idx), generator=torch.Generator().manual_seed(12345)).to(dev)
        half = len(perm) // 2
        oracle_idx, bank.test_idx = bank.test_idx[perm[:half]], bank.test_idx[perm[half:]]

    def backbone_feats(x, grad=True):
        """Backbone output in fp32 (identity for cached features)."""
        with torch.set_grad_enabled(grad and torch.is_grad_enabled()), \
                torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            return model.backbone(x).float()

    history, diag = [], {k: [] for k in ["step", "cls", "sim", "util", "weight", "bad"]}
    best = {"val": -1.0}
    # EMA copy of all weights; it uses no randomness, so the normal model's training is unchanged
    ema = copy.deepcopy(model).requires_grad_(False) if args.ema_decay > 0 else None
    best_ema = {"val": -1.0}
    t_step = t_score = 0.0
    n_scored = 0

    for step in range(args.steps):
        sync(dev)
        t0 = time.perf_counter()
        a, b, c = roles(step, bank.sources)
        ia, xa, ya = bank.sample(a, B, gen)
        ib, xb, yb = bank.sample(b, B, gen)
        ic, xc, yc = bank.sample(c, B, gen)
        batch_idx = {a: ia, b: ib, c: ic}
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
            bad = torch.zeros(len(pairs), dtype=torch.bool, device=dev)
            if args.corrupt and len(pairs):
                pairs, bad = corrupt_pairs(pairs, y[:n_ab], torch.arange(B, n_ab, device=dev), args.corrupt, corrupt_gen)
                sim = (z[pairs[:, 0]] * z[pairs[:, 1]]).sum(1).detach()
            y_den = y[:n_ab] if args.denominator == "neg" else None
            util = None
            if len(pairs) == 0:
                w = torch.ones(0, device=dev)
            elif args.method in TGP_METHODS and step % args.score_every == 0:
                sync(dev)
                ts = time.perf_counter()
                if args.method == "tgp_samedomain":
                    # roles() always puts the lower-index domain in A, so alternate A and B for balance
                    d = b if args.fix_sampling and (step // 3) % 2 else a
                    _, xp, yp = bank.sample(d, args.probe_size or B, probe_gen, exclude=batch_idx[d],
                                            pool=probe_pool.get(d))
                elif args.method == "l2rw":
                    k = (args.probe_size or 3 * B) // 3
                    parts = [bank.sample(d, k, probe_gen, exclude=batch_idx[d] if args.fix_sampling else None,
                                         pool=probe_pool.get(d))[1:] for d in (a, b, c)]
                    xp, yp = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
                elif args.method == "oracle":
                    if finetune:
                        _, xp, yp = bank.sample(bank.target, 256, probe_gen, pool=oracle_idx)
                    else:
                        xp, yp = bank.clean[oracle_idx], bank.labels[oracle_idx]
                elif args.probe_size:
                    _, xp, yp = bank.sample(c, args.probe_size, probe_gen, exclude=ic if args.fix_sampling else None,
                                            pool=probe_pool.get(c))
                else:
                    xp, yp = xc, yc
                # utility is computed on the adapter only (proposal), with backbone features held fixed
                fp = f[n_ab:].detach() if xp is xc else backbone_feats(xp, grad=False)
                g_probe = probe_gradient(model, fp, yp)
                if (step + 1) % args.eval_every == 0:
                    probe_norm = sum((g ** 2).sum() for g in g_probe.values()).sqrt().item()
                if args.judge_noise:
                    g_probe = {k: torch.randn(g.shape, generator=perm_gen, device=dev) for k, g in g_probe.items()}
                util = pair_utilities(model, f[:n_ab].detach(), pairs, g_probe, args.tau, y_den)
                norms = None
                if args.unit_utility or (args.log_grad_norm and step % args.diag_every == 0):
                    norms = pair_grad_norms(model, f[:n_ab].detach(), pairs, args.tau, y_den)
                if args.unit_utility:
                    util = util / norms.clamp_min(1e-12)
                if args.method == "oracle" and args.oracle_mix < 1:
                    pure = util / util.square().mean().sqrt().clamp_min(1e-12)
                    noise = torch.randn(len(util), generator=perm_gen, device=dev)
                    util = args.oracle_mix * pure + (1 - args.oracle_mix ** 2) ** 0.5 * noise
                    if step % args.diag_every == 0 and len(util) > 7:
                        oracle_rho.append(spearman(util, pure))
                if args.log_oracle_rho and args.method != "oracle" and step % args.diag_every == 0 and len(util) > 7:
                    g_target = probe_gradient(model, bank.clean[oracle_idx], bank.labels[oracle_idx])
                    oracle_rho.append(spearman(util, pair_utilities(model, f[:n_ab].detach(), pairs, g_target, args.tau, y_den)))
                if args.method == "l2rw":  # Ren et al.: keep only positive alignment, normalise, no floor/clip
                    pos = util.clamp(min=0)
                    w = pos / pos.mean() if pos.sum() > 0 else torch.zeros_like(pos)
                else:
                    w = (gated_weights if args.gate else bounded_weights)(util, args.floor, args.clip)
                if args.method == "tgp_shuffled":
                    w = w[torch.randperm(len(w), generator=perm_gen, device=dev)]
                if args.log_grad_norm and step % args.diag_every == 0 and len(w) > 7:
                    norm_rho.append((step, spearman(w, norms), (w * norms).mean().item() / norms.mean().item()))
                sync(dev)
                t_score += time.perf_counter() - ts
                n_scored += 1
            elif args.method == "supcon_hard":
                w = bounded_weights(1 - sim, args.floor, args.clip)
            else:
                w = torch.ones(len(pairs), device=dev)
            if len(pairs):
                loss_con = (w.detach() * pair_losses(z, pairs, args.tau, y_den)).mean()

            if util is not None and step % args.diag_every == 0:
                diag["step"].append(np.full(len(pairs), step))
                diag["cls"].append(y[pairs[:, 0]].cpu().numpy())
                diag["sim"].append(sim.cpu().numpy())
                diag["util"].append(util.cpu().numpy())
                diag["weight"].append(w.cpu().numpy())
                diag["bad"].append(bad.cpu().numpy())

        elif args.method == "pcl":
            z = F.normalize(model.proj(h), dim=1)
            proxies = F.normalize(model.proxy_proj(model.classifier.weight), dim=1)
            loss_con = pcl_loss(z, proxies, y, args.tau)

        elif args.method == "judge_ce":
            _, xp, yp = bank.sample(c, args.probe_size, probe_gen, exclude=ic if args.fix_sampling else None, pool=probe_pool[c])
            loss_con = F.cross_entropy(model.classifier(model.adapter(xp)), yp)

        elif args.method == "erm_target":
            if finetune:
                _, xt, yt = bank.sample(bank.target, 256, probe_gen, pool=oracle_idx)
            else:
                xt, yt = bank.clean[oracle_idx], bank.labels[oracle_idx]
            loss_con = F.cross_entropy(model.classifier(model.adapter(backbone_feats(xt))), yt)

        loss = loss_cls + args.lam * loss_con
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        sync(dev)
        t_step += time.perf_counter() - t0
        if ema is not None:  # after timing, so ms_per_step stays comparable with older runs
            with torch.no_grad():
                decay = min(args.ema_decay, (1 + step) / (10 + step))  # short warm-up
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1 - decay)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)

        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            va, te = accuracy(model, bank, "val", amp), accuracy(model, bank, "test", amp)
            history.append({"step": step + 1, "val": va, "test": te,
                            "loss_cls": loss_cls.item(), "loss_con": loss_con.item(),
                            "probe_grad_norm": probe_norm})
            if judge_idx is not None:
                history[-1].update(judge_losses(model, bank, judge_idx, true_labels))
            if va > best["val"]:
                best = {"val": va, "test": te, "step": step + 1}
            if ema is not None:
                va_e, te_e = accuracy(ema, bank, "val", amp), accuracy(ema, bank, "test", amp)
                history[-1].update({"val_ema": va_e, "test_ema": te_e})
                if va_e > best_ema["val"]:
                    best_ema = {"val": va_e, "test": te_e, "step": step + 1}

    result = {
        "config": vars(args),
        "best_val": best["val"], "test_at_best_val": best["test"], "best_step": best["step"],
        "final_val": history[-1]["val"], "final_test": history[-1]["test"],
        "ms_per_step": 1000 * t_step / args.steps,
        "ms_scoring_per_scored_step": 1000 * t_score / max(n_scored, 1),
        "history": history,
    }
    if ema is not None:
        result.update({"best_val_ema": best_ema["val"], "test_at_best_val_ema": best_ema["test"],
                       "best_step_ema": best_ema["step"], "final_val_ema": history[-1]["val_ema"],
                       "final_test_ema": history[-1]["test_ema"]})
    if args.save_model:
        def half(m):
            return {k: (v.half() if v.is_floating_point() else v).cpu() for k, v in m.state_dict().items()}
        torch.save({"model": half(model), "ema": half(ema) if ema is not None else None, "config": vars(args),
                    "step": args.steps}, os.path.join(out, "model.pt"))
    if norm_rho:  # [step, Spearman(weight, gradient norm), mean gradient norm under the weights / plain mean]
        result["weight_vs_grad_norm"] = norm_rho
    if oracle_rho:
        result["score_vs_oracle_rho"] = float(np.nanmean(oracle_rho))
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


def spearman(a, b):
    from scipy.stats import spearmanr
    return spearmanr(a.cpu().numpy(), b.cpu().numpy()).statistic


def auroc(score, positive):
    """Probability that a random positive item outranks a random negative one."""
    from scipy.stats import rankdata
    n1, n0 = int(positive.sum()), int((~positive).sum())
    if not n1 or not n0:
        return None
    return float((rankdata(score)[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def summarize_diag(d):
    from scipy.stats import spearmanr
    rho = spearmanr(d["util"], 1 - d["sim"]).statistic if len(d["util"]) > 2 else float("nan")
    return {
        "n_pairs": int(len(d["util"])),
        "frac_positive_utility": float((d["util"] > 0).mean()),
        "spearman_utility_vs_hardness": float(rho),
        "weight_max_mean": float(d["weight"].max()),  # the maximum; old key name kept for existing scripts
        # corrupted pairs only: how well does low utility / high distance flag a wrong-class partner?
        "auroc_bad_low_utility": auroc(-d["util"], d["bad"]),
        "auroc_bad_high_distance": auroc(-d["sim"], d["bad"]),
        "weight_on_bad_pairs": float(d["weight"][d["bad"]].mean() / max(d["weight"].mean(), 1e-12)) if d["bad"].any()
        else None,  # relative to the average pair
    }


def sync(dev):
    if str(dev).startswith("cuda"):
        torch.cuda.synchronize()


if __name__ == "__main__":
    train(get_args())
