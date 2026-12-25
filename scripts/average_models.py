"""Average the fine-tuned models instead of choosing one method. Needs the saved model.pt files; trains nothing.

    python scripts/average_models.py --ema_only                       EMA vs normal weights, from result.json only
    python scripts/average_models.py --models <folder with model.pt>  everything (evaluation only)

Everything is a uniform average fixed in advance. Nothing is chosen with target accuracy.
  single            mean accuracy of the individual final models
  weights: 8 methods, 1 seed      one averaged network (runs with the same seed start from the same weights)
  probs:   8 methods, 1 seed      averaged predictions
  probs:   ERM, 3 seeds           size-matched control without method diversity
  probs:   3 methods, 3 seeds     ERM, SupCon and TGP, each from a different seed (same size as the control)
  probs:   all                    every model for that target
"""
import argparse
import glob
import itertools
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tgp.data import DOMAINS  # noqa: E402
from tgp.images import ImageBank  # noqa: E402
from tgp.model import AdapterNet, ResNetBackbone  # noqa: E402


def name_of(config):
    return os.path.basename(config["out_dir"].replace("\\", "/").rstrip("/"))


def ema_report(root):
    runs = {}
    for p in glob.glob(os.path.join(root, "**", "result.json"), recursive=True):
        with open(p) as f:
            r = json.load(f)
        if "test_at_best_val_ema" in r:
            runs[(name_of(r["config"]), r["config"]["target"], r["config"]["seed"])] = r
    print(f"EMA vs normal weights, {len(runs)} runs. Checkpoint chosen on source validation for each.")
    print(f"{'variant':<22}{'runs':>5}{'normal':>9}{'EMA':>8}{'diff':>8}{'EMA wins':>10}")
    groups = defaultdict(list)
    for (v, _, _), r in runs.items():
        for key in (v, "ALL"):
            groups[key].append((100 * r["test_at_best_val"], 100 * r["test_at_best_val_ema"]))
    for v, x in sorted(groups.items(), key=lambda kv: kv[0] == "ALL"):
        x = np.array(x)
        print(f"{v:<22}{len(x):>5}{x[:, 0].mean():>9.2f}{x[:, 1].mean():>8.2f}{(x[:, 1] - x[:, 0]).mean():>+8.2f}"
              f"{(x[:, 1] > x[:, 0]).sum():>6}/{len(x)}")
    cells = defaultdict(list)
    for (_, t, s), r in runs.items():
        cells[(t, s)].append(100 * (r["test_at_best_val_ema"] - r["test_at_best_val"]))
    d = [np.mean(v) for v in cells.values()]
    if len(d) > 1:
        half = stats.t.ppf(0.975, len(d) - 1) * np.std(d, ddof=1) / len(d) ** 0.5
        print(f"mean over {len(d)} (target, seed) cells: {np.mean(d):+.2f}, 95% interval "
              f"[{np.mean(d) - half:+.2f}, {np.mean(d) + half:+.2f}]")


@torch.no_grad()
def predict(net, state, batches, amp):
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    net.eval()
    out = []
    for x in batches():
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out.append(net(x)[1].float().softmax(1))
    return torch.cat(out)


def mean_state(states):
    return {k: torch.stack([s[k].float() for s in states]).mean(0) if states[0][k].is_floating_point()
            else states[0][k] for k in states[0]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results/fixes/finetune")
    ap.add_argument("--models", default="results/fixes/finetune")
    ap.add_argument("--images", default="data/pacs_images.pt")
    ap.add_argument("--ema_only", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    ema_report(args.results)
    if args.ema_only:
        return
    paths = {}
    for p in sorted(glob.glob(os.path.join(args.models, "**", "model.pt"), recursive=True)):
        c = torch.load(p, map_location="cpu")["config"]
        paths.setdefault((c["target"], c["seed"], name_of(c)), p)  # keeps one copy of duplicated shards
    methods, seeds = sorted({k[2] for k in paths}), sorted({k[1] for k in paths})
    print(f"\n{len(paths)} models: {len(methods)} variants, seeds {seeds}")
    net = AdapterNet(backbone=ResNetBackbone("resnet18")).to(args.device)
    amp = str(args.device).startswith("cuda")
    table = {w: defaultdict(dict) for w in ("model", "ema")}
    for target in DOMAINS:
        bank = ImageBank(args.images, target, args.device)
        y = bank.labels[bank.test_idx]
        for which in table:
            probs, res = {}, defaultdict(list)

            def acc(p):
                return 100 * (p.argmax(1) == y).float().mean().item()

            def test_batches():
                return (x for x, _ in bank.eval_batches("test"))

            for s in seeds:
                here = [m for m in methods if (target, s, m) in paths]
                states = [torch.load(paths[(target, s, m)], map_location="cpu")[which] for m in here]
                if any(st is None for st in states):
                    continue
                for m, st in zip(here, states):
                    probs[(m, s)] = predict(net, st, test_batches, amp)
                    res["single: all methods"].append(acc(probs[(m, s)]))
                    if m == "erm":
                        res["single: ERM"].append(acc(probs[(m, s)]))
                if len(here) == len(methods):
                    n = len(methods)
                    res[f"weights: {n} methods, 1 seed"].append(acc(predict(net, mean_state(states), test_batches, amp)))
                    res[f"probs: {n} methods, 1 seed"].append(acc(sum(probs[(m, s)] for m in here)))
            erm = [probs[("erm", s)] for s in seeds if ("erm", s) in probs]
            if len(erm) == 3:
                res["probs: ERM, 3 seeds"].append(acc(sum(erm)))
            trio = ("erm", "supcon", "tgp")
            for perm in itertools.permutations(seeds):
                if len(perm) == 3 and all((m, s) in probs for m, s in zip(trio, perm)):
                    res["probs: 3 methods, 3 seeds"].append(acc(sum(probs[k] for k in zip(trio, perm))))
            if len(probs) == len(methods) * len(seeds):
                res["probs: all"].append(acc(sum(probs.values())))
            for k, v in res.items():
                table[which][k][target] = float(np.mean(v))
        print(f"done {target}", flush=True)
    for which, title in (("model", "final weights"), ("ema", "EMA weights")):
        print(f"\nTarget accuracy, {title}\n{'':<32}" + "".join(f"{t[:7]:>9}" for t in DOMAINS) + f"{'avg':>8}")
        for k, row in table[which].items():
            avg = f"{np.mean(list(row.values())):>8.2f}" if len(row) == len(DOMAINS) else "       -"
            print(f"{k:<32}" + "".join(f"{row[t]:>9.2f}" if t in row else "        -" for t in DOMAINS) + avg)


if __name__ == "__main__":
    main()
