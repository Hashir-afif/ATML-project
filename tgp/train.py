"""Train one (method, target domain, seed) run on cached features (PACS or Office-Home) or images.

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

from .data import DATASETS, ClassTable, FeatureBank, add_shortcut, reserve_probe_images, roles
from .losses import bounded_weights, corrupt_pairs, gated_weights, pair_losses, pcl_loss, reweight_by_class, select_hard_pairs
from .images import ImageBank
from .model import AdapterNet, ResNetBackbone
from .utility import alignment, example_utilities, pair_utilities, probe_gradient

METHODS = ["erm", "supcon", "supcon_hard", "pcl", "tgp", "tgp_shuffled", "tgp_samedomain", "l2rw", "oracle", "erm_target"]
PAIR_METHODS = {"supcon", "supcon_hard", "tgp", "tgp_shuffled", "tgp_samedomain", "l2rw", "oracle"}
TGP_METHODS = {"tgp", "tgp_shuffled", "tgp_samedomain", "l2rw", "oracle"}  # methods that score pairs by utility


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=METHODS, required=True)
    ap.add_argument("--dataset", choices=list(DATASETS), default="pacs")
    ap.add_argument("--target", choices=[d for v in DATASETS.values() for d in v["domains"]], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--features", default=None, help="default data/<dataset>_resnet18_feats.pt")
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
    ap.add_argument("--oracle_split", action="store_true",
                    help="ANALYSIS ONLY: hide half the target domain for the oracle and test on the other half")
    ap.add_argument("--oracle_probe", type=int, default=0,
                    help="oracle without --classes_per_batch: judge of this many random labelled target images per step; 0 = all of them")
    ap.add_argument("--weight_on", choices=["pairs", "examples"], default="pairs",
                    help="examples: the extra loss is the weighted cross-entropy of the images of the two pair domains, not a pair loss. "
                         "Same judge, usefulness rule and weight rule")
    ap.add_argument("--reweight", choices=["none", "class_only", "within_class", "class_prior"], default="none",
                    help="ANALYSIS ONLY (oracle; class_prior also with erm, on its cross-entropy). class_only: the mean weight of the item's class in the "
                         "batch; within_class: weight / that mean; class_prior: no judge, class frequency in the labelled target half / in the sources")
    ap.add_argument("--log_alignment", action="store_true",
                    help="log cosine(weighted gradient, judge gradient) and reach at 5 checkpoints; training is unchanged")
    ap.add_argument("--oracle_full", action="store_true",
                    help="with --classes_per_batch: oracle and erm_target use the whole labelled target half at every step, as on PACS")
    ap.add_argument("--oracle_mix", type=float, default=1.0,
                    help="oracle signal quality: 1 = true target utility, 0 = pure noise")
    ap.add_argument("--log_oracle_rho", action="store_true",
                    help="ANALYSIS ONLY: also log how well this method's scores agree with the target utility (frozen, needs "
                         "--oracle_split); training is unchanged")
    ap.add_argument("--shortcut", type=float, default=1.0,
                    help="fraction of each class kept outside its home domain (1 = normal data); use for ALL methods")
    ap.add_argument("--corrupt", type=float, default=0.0,
                    help="fraction of positive pairs whose partner is swapped for a wrong-class image")
    ap.add_argument("--classes_per_batch", type=int, default=0,
                    help="class-balanced batches: every step pick this many classes, the same number of images of each from every "
                         "source domain, and draw the probe from the same classes (frozen only); 0 = ordinary random batches")
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--diag_every", type=int, default=10, help="store pair diagnostics every k steps")
    ap.add_argument("--ema_decay", type=float, default=0.0,
                    help="also evaluate an exponential moving average of the weights (e.g. 0.999); 0 = off")
    ap.add_argument("--save_model", action="store_true",
                    help="save the final model (and EMA copy) to <run dir>/model.pt in fp16")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    args.features = args.features or f"data/{args.dataset}_resnet18_feats.pt"
    return args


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


@torch.no_grad()
def test_by_class(model, bank, num_classes):
    """Correct answers and images per class on the test set (cached features)."""
    model.eval()
    x, y = bank.eval_set("test")
    hit = y[model(x)[1].argmax(1) == y]
    model.train()
    return {"correct": torch.bincount(hit, minlength=num_classes).tolist(), "images": torch.bincount(y, minlength=num_classes).tolist()}


ALIGN_AT, ALIGN_STEPS = (100, 500, 1000, 2000, 2900), 12  # each checkpoint averages 12 steps: 4 full rotations of the judge domain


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
    if finetune:
        bank = ImageBank(args.images or f"data/{args.dataset}_images.pt", args.target, dev)
        model = AdapterNet(num_classes=ds["classes"], dropout=args.dropout,
                           backbone=ResNetBackbone(args.backbone, args.finetune)).to(dev)
        bb = [p for p in model.backbone.parameters() if p.requires_grad]
        heads = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
        groups = [{"params": heads, "lr": args.lr}, {"params": bb, "lr": args.backbone_lr}]
    else:
        bank = FeatureBank(args.features, args.target, dev, args.dataset)
        model = AdapterNet(num_classes=ds["classes"], dropout=args.dropout).to(dev)
        groups = model.parameters()
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    B = args.batch_per_domain
    if args.probe_holdout and args.method in TGP_METHODS - {"oracle"} and not args.probe_size:
        raise ValueError("--probe_holdout needs --probe_size > 0")
    if args.shortcut < 1:
        add_shortcut(bank, args.shortcut)
    examples = args.weight_on == "examples"
    if (examples or args.log_alignment) and (args.method not in ("tgp", "tgp_shuffled", "oracle") or finetune or args.corrupt or args.score_every != 1):
        raise ValueError("--weight_on examples and --log_alignment need cached features and tgp, tgp_shuffled or oracle at every step")
    if examples and args.log_oracle_rho:
        raise ValueError("--log_oracle_rho scores pairs, not examples")
    if args.oracle_probe and (args.classes_per_batch or finetune):
        raise ValueError("--oracle_probe is for cached features without --classes_per_batch")
    if args.reweight != "none" and (finetune or not args.oracle_split or args.oracle_mix != 1 or args.log_alignment
                                    or args.method not in (("oracle", "erm") if args.reweight == "class_prior" else ("oracle",))):
        raise ValueError("--reweight needs cached features, --oracle_split and method oracle with --oracle_mix 1 (class_prior: or erm)")
    K = args.classes_per_batch
    if K and (finetune or not args.fix_sampling or not args.probe_holdout or B % K or args.probe_size % K or not args.probe_size
              or args.method in ("tgp_samedomain", "l2rw")):
        raise ValueError("--classes_per_batch needs frozen features, --fix_sampling, --probe_holdout, a --probe_size, batch and probe "
                         "sizes that divide by it, and a method whose probe comes from one domain")
    probe_pool = reserve_probe_images(bank, args.probe_holdout, per_class=K > 0 or args.dataset != "pacs") if args.probe_holdout else {}
    # separate streams, so probe draws and weight shuffles cannot change later training batches
    probe_gen = torch.Generator(device=dev).manual_seed(args.seed + 10_000) if args.fix_sampling else gen
    perm_gen = torch.Generator(device=dev).manual_seed(args.seed + 20_000) if args.fix_sampling else gen
    corrupt_gen = torch.Generator(device=dev).manual_seed(args.seed + 30_000)
    probe_norm, oracle_rho, aligned = None, [], []
    if (args.method in ("oracle", "erm_target") or args.log_oracle_rho) and not args.oracle_split:
        raise ValueError("method 'oracle' / 'erm_target' and --log_oracle_rho need --oracle_split, so that it is never tested on its own probe images")
    if args.log_oracle_rho and finetune:
        raise ValueError("--log_oracle_rho is only implemented for cached features")
    if args.oracle_split:
        perm = torch.randperm(len(bank.test_idx), generator=torch.Generator().manual_seed(12345)).to(dev)
        half = len(perm) // 2
        oracle_idx, bank.test_idx = bank.test_idx[perm[:half]], bank.test_idx[perm[half:]]

    prior = None
    if args.reweight == "class_prior":
        def freq(idx):
            return torch.bincount(bank.labels[idx], minlength=ds["classes"]).float() / len(idx)
        prior = freq(oracle_idx) / torch.stack([freq(bank.train_idx[d]) for d in bank.sources]).mean(0).clamp_min(1e-12)

    if K:  # every class must be available to every role; classes are drawn from the training stream, so all methods share them
        tables = {d: ClassTable(bank.train_idx[d], bank.labels, ds["classes"]) for d in bank.sources}
        probe_tables = {d: ClassTable(probe_pool[d], bank.labels, ds["classes"]) for d in bank.sources}
        counts = [t.count for t in (*tables.values(), *probe_tables.values())]
        if args.oracle_split:
            probe_tables[bank.target] = ClassTable(oracle_idx, bank.labels, ds["classes"])
            counts.append(probe_tables[bank.target].count)
        usable = torch.where(torch.stack(counts).min(0).values > 0)[0]

    def draw_classes(table, classes, n, g):
        idx = table.draw(classes, n // K, g)
        views = torch.randint(bank.num_views, (n,), generator=g, device=dev)
        return idx, bank.aug[idx, views], bank.labels[idx]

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
        if K:
            classes = usable[torch.randperm(len(usable), generator=gen, device=dev)[:K]]
            (ia, xa, ya), (ib, xb, yb), (ic, xc, yc) = (draw_classes(tables[d], classes, B, gen) for d in (a, b, c))
        else:
            ia, xa, ya = bank.sample(a, B, gen)
            ib, xb, yb = bank.sample(b, B, gen)
            ic, xc, yc = bank.sample(c, B, gen)
        batch_idx = {a: ia, b: ib, c: ic}
        x, y = torch.cat([xa, xb, xc]), torch.cat([ya, yb, yc])
        dom = torch.tensor([a] * B + [b] * B + [c] * B, device=dev)

        f = backbone_feats(x)
        h = model.adapter(f)
        logits = model.classifier(h)
        if prior is not None and args.method == "erm":
            loss_cls = (reweight_by_class(None, y, "class_prior", ds["classes"], prior) * F.cross_entropy(logits, y, reduction="none")).mean()
        else:
            loss_cls = F.cross_entropy(logits, y)
        loss_con = torch.zeros((), device=dev)

        if args.method in PAIR_METHODS:
            n_ab = 2 * B
            z = F.normalize(model.proj(h[:n_ab]), dim=1)
            if examples:  # item i is image i itself; the hardest-pair selection is not used
                pairs, sim = torch.arange(n_ab, device=dev)[:, None].expand(-1, 2), torch.zeros(n_ab, device=dev)
            else:
                pairs, sim = select_hard_pairs(z, y[:n_ab], dom[:n_ab], a, b, args.max_pairs, args.pair_mode, gen)
            bad = torch.zeros(len(pairs), dtype=torch.bool, device=dev)
            if args.corrupt and len(pairs):
                pairs, bad = corrupt_pairs(pairs, y[:n_ab], torch.arange(B, n_ab, device=dev), args.corrupt, corrupt_gen)
                sim = (z[pairs[:, 0]] * z[pairs[:, 1]]).sum(1).detach()
            y_den = y[:n_ab] if args.denominator == "neg" else None
            util = None
            if len(pairs) == 0:
                w = torch.ones(0, device=dev)
            elif prior is not None:
                w = reweight_by_class(None, y[pairs[:, 0]], "class_prior", ds["classes"], prior)
                util = torch.zeros_like(w)  # nothing is scored; the weights still go to diag.npz
            elif args.method in TGP_METHODS and step % args.score_every == 0:
                sync(dev)
                ts = time.perf_counter()
                if K and args.oracle_full and args.method == "oracle":  # exactly what the oracle does without --classes_per_batch
                    xp, yp = bank.clean[oracle_idx], bank.labels[oracle_idx]
                elif K:  # same classes as the batch; the perfect signal differs from TGP only in the domain of its judge
                    _, xp, yp = draw_classes(probe_tables[bank.target if args.method == "oracle" else c], classes, args.probe_size, probe_gen)
                elif args.method == "tgp_samedomain":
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
                    elif args.oracle_probe:
                        _, xp, yp = bank.sample(bank.target, args.oracle_probe, probe_gen, pool=oracle_idx)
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
                if examples:
                    util = example_utilities(model, f[:n_ab].detach(), y[:n_ab], g_probe)
                else:
                    util = pair_utilities(model, f[:n_ab].detach(), pairs, g_probe, args.tau, y_den)
                if args.method == "oracle" and args.oracle_mix < 1:
                    pure = util / util.square().mean().sqrt().clamp_min(1e-12)
                    noise = torch.randn(len(util), generator=perm_gen, device=dev)
                    util = args.oracle_mix * pure + (1 - args.oracle_mix ** 2) ** 0.5 * noise
                    if step % args.diag_every == 0 and len(util) > 7:
                        oracle_rho.append(spearman(util, pure))
                if args.log_oracle_rho and args.method != "oracle" and step % args.diag_every == 0 and len(util) > 7:
                    ref = oracle_idx[torch.isin(bank.labels[oracle_idx], classes)] if K else oracle_idx
                    g_target = probe_gradient(model, bank.clean[ref], bank.labels[ref])
                    oracle_rho.append(spearman(util, pair_utilities(model, f[:n_ab].detach(), pairs, g_target, args.tau, y_den)))
                if args.method == "l2rw":  # Ren et al.: keep only positive alignment, normalise, no floor/clip
                    pos = util.clamp(min=0)
                    w = pos / pos.mean() if pos.sum() > 0 else torch.zeros_like(pos)
                else:
                    w = (gated_weights if args.gate else bounded_weights)(util, args.floor, args.clip)
                if args.reweight != "none":
                    w = reweight_by_class(w, y[pairs[:, 0]], args.reweight, ds["classes"])
                if args.method == "tgp_shuffled":
                    w = w[torch.randperm(len(w), generator=perm_gen, device=dev)]
                sync(dev)
                t_score += time.perf_counter() - ts
                n_scored += 1
            elif args.method == "supcon_hard":
                w = bounded_weights(1 - sim, args.floor, args.clip)
            else:
                w = torch.ones(len(pairs), device=dev)
            if len(pairs):
                item = (F.cross_entropy(logits[:n_ab], y[:n_ab], reduction="none") if examples else pair_losses(z, pairs, args.tau, y_den))
                loss_con = (w.detach() * item).mean()
                if args.log_alignment and any(s <= step < s + ALIGN_STEPS for s in ALIGN_AT):
                    aligned.append((step, *alignment(model, item, w, g_probe)))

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

        elif args.method == "erm_target":
            if K and not args.oracle_full:  # exactly the labelled target images the perfect signal would see
                _, xt, yt = draw_classes(probe_tables[bank.target], classes, args.probe_size, probe_gen)
            elif finetune:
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
            if va > best["val"]:
                best = {"val": va, "test": te, "step": step + 1, "by_class": None if finetune else test_by_class(model, bank, ds["classes"])}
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
        "test_by_class_at_best_val": best["by_class"],
        "gpu": torch.cuda.get_device_name(dev) if str(dev).startswith("cuda") else "cpu",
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
    if aligned:  # [step, cosine of the weighted gradient with the judge gradient, reach]
        result["alignment"] = aligned
    if oracle_rho:
        result["score_vs_oracle_rho"] = float(np.nanmean(oracle_rho))
    if diag["step"]:
        d = {k: np.concatenate(v) for k, v in diag.items()}
        np.savez_compressed(os.path.join(out, "diag.npz"), **d)
        result["diag_summary"] = summarize_diag(d)
    with open(os.path.join(out, "result.json.tmp"), "w") as f:  # a run that is cut off never leaves half a result
        json.dump(result, f, indent=1)
    os.replace(os.path.join(out, "result.json.tmp"), os.path.join(out, "result.json"))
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
