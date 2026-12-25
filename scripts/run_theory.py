"""Does a noisy judge hurt TGP by favouring pairs with large gradients? (docs/theory/tgp_theory.pdf, Proposition 7)

    python scripts/run_theory.py --dry          count the runs
    python scripts/run_theory.py --time         time one run of the slowest variant, then stop
    python scripts/run_theory.py                run everything; finished runs are skipped
    python scripts/run_theory.py --summary      tables only

Frozen ResNet-18 features, lambda 1, corrected settings, seeds 10-14, all 4 targets. These seeds are new: the effect being
explained was first seen on seeds 0-2. All rows are tested on half of the target domain.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
from scipy import stats

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from tgp.data import DOMAINS  # noqa: E402
from tgp.system import keep_awake  # noqa: E402
from tgp.train import get_args, run_dir, train  # noqa: E402

COMMON = ["--fix_sampling", "--probe_holdout", "0.2", "--probe_size", "128", "--denominator", "neg", "--oracle_split",
          "--lam", "1.0", "--floor", "0", "--clip", "3"]
LOG = ["--log_grad_norm", "--diag_every", "50"]
VARIANTS = {  # name -> flags
    "random_weights": ["--method", "oracle", "--oracle_mix", "0"] + LOG,
    "tgp": ["--method", "tgp"] + LOG,
    "tgp_shuffled": ["--method", "tgp_shuffled"] + LOG,
    "noise_judge": ["--method", "tgp", "--judge_noise"] + LOG,
    "tgp_unit": ["--method", "tgp", "--unit_utility"] + LOG,
    "noise_judge_unit": ["--method", "tgp", "--judge_noise", "--unit_utility"] + LOG,
    "erm": ["--method", "erm"],
}
SEEDS = range(10, 15)
# fixed before any run: (label, first, second)
COMPARISONS = [
    ("1. Does TGP still lose to random weights?", "tgp", "random_weights"),
    ("2. Does a judge with NO information lose to random weights?", "noise_judge", "random_weights"),
    ("3. Does removing gradient size help TGP?", "tgp_unit", "tgp"),
    ("4. Does it close the gap to random weights?", "tgp_unit", "random_weights"),
    ("5. Does it also help the no-information judge?", "noise_judge_unit", "noise_judge"),
    ("6. TGP against its own shuffled weights", "tgp", "tgp_shuffled"),
]


def jobs(base):
    return [get_args(flags + COMMON + ["--target", t, "--seed", str(s), "--out_dir", os.path.join(base, name)])
            for s in SEEDS for name, flags in VARIANTS.items() for t in DOMAINS]


def finished(a):
    return os.path.exists(os.path.join(run_dir(a), "result.json"))


def summary(base):
    acc, logs = {}, {}
    for p in glob.glob(os.path.join(base, "*", "*", "*", "seed*", "result.json")):
        with open(p) as f:
            r = json.load(f)
        name = os.path.relpath(p, base).split(os.sep)[0]
        if name not in VARIANTS:
            continue
        acc.setdefault(name, {})[(r["config"]["target"], r["config"]["seed"])] = 100 * r["test_at_best_val"]
        logs.setdefault(name, []).extend(r.get("weight_vs_grad_norm", []))
    # a seed counts only when all four targets are done; its score is the mean over targets
    seeds = {n: {s: np.mean([a[(t, s)] for t in DOMAINS]) for s in SEEDS if all((t, s) in a for t in DOMAINS)}
             for n, a in acc.items()}
    print(f"\nTarget accuracy (half of the target domain), mean over complete seeds\n{'variant':<20}"
          + "".join(f"{t[:7]:>9}" for t in DOMAINS) + f"{'avg':>8}{'std':>7}{'seeds':>7}")
    for n in VARIANTS:
        v = seeds.get(n, {})
        if not v:
            print(f"{n:<20}  no complete seed yet")
            continue
        std = np.std(list(v.values()), ddof=1) if len(v) > 1 else float("nan")
        print(f"{n:<20}" + "".join(f"{np.mean([acc[n][(t, s)] for s in v]):>9.2f}" for t in DOMAINS)
              + f"{np.mean(list(v.values())):>8.2f}{std:>7.2f}{len(v):>7}")
    print("\nPlanned comparisons: difference in points [95% t-interval over seeds]")
    for label, a, b in COMPARISONS:
        both = sorted(set(seeds.get(a, {})) & set(seeds.get(b, {})))
        if len(both) < 2:
            print(f"{label:<62} needs at least 2 complete seeds")
            continue
        d = np.array([seeds[a][s] - seeds[b][s] for s in both])
        half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
        print(f"{label:<62} {d.mean():+.2f} [{d.mean() - half:+.2f}, {d.mean() + half:+.2f}]")
    edges = [0, 500, 1000, 1500, 2000, 2500, 3000]
    for title, col in (("Average gradient size under the weights, divided by the plain average (1 = no tilt towards large gradients)", 2),
                       ("Rank correlation between a pair's weight and its gradient size", 1)):
        print(f"\n{title}, by training step\n{'variant':<20}" + "".join(f"{f'{lo}-{hi}':>11}" for lo, hi in zip(edges, edges[1:])))
        for n in VARIANTS:
            x = np.array(logs.get(n, []), dtype=float).reshape(-1, 3)
            if not len(x):
                continue
            cells = [x[(x[:, 0] >= lo) & (x[:, 0] < hi), col] for lo, hi in zip(edges, edges[1:])]
            print(f"{n:<20}" + "".join(f"{np.nanmean(c):>11.2f}" if len(c) else f"{'-':>11}" for c in cells))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="results/theory/weights")
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th job, starting from i")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--features", default="data/pacs_resnet18_feats.pt")
    ap.add_argument("--steps", type=int, default=3000, help="only for smoke tests; keep 3000 for real runs")
    args = ap.parse_args()
    if args.summary:
        return summary(args.base)
    i, n = map(int, args.shard.split("/"))
    todo = jobs(args.base)
    for a in todo:
        a.features, a.steps = args.features, args.steps
        a.eval_every = min(a.eval_every, args.steps)
    mine = todo[i::n]
    left = [a for a in mine if not finished(a)]
    print(f"{len(mine)} runs in this shard, {len(left)} still to do", flush=True)
    if args.dry:
        return
    keep_awake()
    if args.time:
        a = next(a for a in todo if a.unit_utility)
        a.out_dir = os.path.join(args.base + "_timing", "tgp_unit")
        t0 = time.time()
        train(a)
        dt = time.time() - t0
        print(f"slowest variant: {dt:.0f} s per run, so at most {dt * len(left) / 3600:.1f} h for this shard")
        return
    for k, a in enumerate(left, 1):
        print(f"[{k}/{len(left)}] {os.path.basename(a.out_dir)}", end=" ", flush=True)
        train(a)
    summary(args.base)


if __name__ == "__main__":
    main()
