"""Does TGP learn its judge's labels? Wrong labels ONLY on the reserved judge images: 0, 20 and 40%.

    python scripts/run_judge_labels.py [--shard 0/2]     run; finished runs are skipped
    python scripts/run_judge_labels.py --dry | --summary

Fixed on 25 December 2026, before any run. Frozen PACS features, lambda 1, corrected flags, seeds 10-14, all 4 targets, 140 runs:
  tgp       at each flip level
  judge_ce  at each flip level: ERM + cross-entropy on the same judge images, i.e. training on the judge openly
  random    once: random pair weights, which never use the judge
Prediction: TGP gets worse as the judge's labels get worse and tracks judge_ce; random weights cannot change.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tgp.data import DOMAINS  # noqa: E402
from tgp.system import keep_awake  # noqa: E402
from tgp.train import get_args, run_dir, train  # noqa: E402

COMMON = ["--fix_sampling", "--probe_holdout", "0.2", "--probe_size", "128", "--denominator", "neg", "--oracle_split", "--lam", "1.0",
          "--floor", "0", "--clip", "3", "--log_judge_loss"]
FLIPS, SEEDS = ("0", "0.2", "0.4"), range(10, 15)
VARIANTS = {"random": ["--method", "oracle", "--oracle_mix", "0"],
            **{f"{m}__flip{q}": ["--method", m, "--judge_flip", q] for m in ("tgp", "judge_ce") for q in FLIPS}}
COMPARE = [("tgp__flip0.4", "tgp__flip0"), ("tgp__flip0.2", "tgp__flip0"), ("judge_ce__flip0.4", "judge_ce__flip0"),
           ("judge_ce__flip0.2", "judge_ce__flip0"), *[(f"tgp__flip{q}", f"judge_ce__flip{q}") for q in FLIPS],
           *[(f"tgp__flip{q}", "random") for q in FLIPS]]


def jobs(base, features):
    return [get_args([*f, *COMMON, "--features", features, "--target", t, "--seed", str(s), "--out_dir", os.path.join(base, n)])
            for s in SEEDS for n, f in VARIANTS.items() for t in DOMAINS]


def summary(base):
    runs = {}
    for p in glob.glob(os.path.join(base, "*", "*", "*", "seed*", "result.json")):
        with open(p) as f:
            r = json.load(f)
        runs.setdefault(os.path.relpath(p, base).split(os.sep)[0], {})[(r["config"]["target"], r["config"]["seed"])] = r
    seeds = {n: {s: 100 * np.mean([rs[(t, s)]["test_at_best_val"] for t in DOMAINS]) for s in SEEDS if all((t, s) in rs for t in DOMAINS)}
             for n, rs in runs.items()}
    print(f"PACS, frozen, lambda 1: target accuracy (half of the target) and final loss on the reserved judge images; {sum(map(len, runs.values()))}/140 runs\n")
    print(f"{'variant':<20}" + "".join(f"{t[:7]:>9}" for t in DOMAINS) + f"{'avg':>8}{'std':>7}{'seeds':>7}{'judge loss':>12}{'true labels':>13}")
    for n in VARIANTS:
        v = seeds.get(n)
        if not v:
            print(f"{n:<20}  no complete seed yet")
            continue
        last = [r["history"][-1] for (t, s), r in runs[n].items() if s in v]
        print(f"{n:<20}" + "".join(f"{100 * np.mean([runs[n][(t, s)]['test_at_best_val'] for s in v]):>9.2f}" for t in DOMAINS)
              + f"{np.mean(list(v.values())):>8.2f}{np.std(list(v.values()), ddof=1) if len(v) > 1 else float('nan'):>7.2f}{len(v):>7}"
              + f"{np.mean([h['judge_loss'] for h in last]):>12.3f}{np.mean([h['judge_loss_true'] for h in last]):>13.3f}")
    print("\nPlanned comparisons, paired by seed [95% t-interval]")
    for a, b in COMPARE:
        both = sorted(set(seeds.get(a, {})) & set(seeds.get(b, {})))
        if len(both) < 2:
            print(f"  {a + ' - ' + b:<42} needs at least 2 complete seeds")
            continue
        d = np.array([seeds[a][s] - seeds[b][s] for s in both])
        half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
        print(f"  {a + ' - ' + b:<42} {d.mean():+.2f} [{d.mean() - half:+.2f}, {d.mean() + half:+.2f}]")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="results/judge_labels")
    ap.add_argument("--features", default="data/pacs_resnet18_feats.pt")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--steps", type=int, default=3000, help="only for smoke tests")
    a = ap.parse_args()
    if a.summary:
        return summary(a.base)
    i, n = map(int, a.shard.split("/"))
    mine = jobs(a.base, a.features)[i::n]
    for j in mine:
        j.steps, j.eval_every = a.steps, min(j.eval_every, a.steps)
    todo = [j for j in mine if not os.path.exists(os.path.join(run_dir(j), "result.json"))]
    print(f"judge labels: {len(mine)} runs in this shard, {len(todo)} still to do", flush=True)
    if a.dry:
        return
    keep_awake()
    for k, j in enumerate(todo, 1):
        print(f"[{k}/{len(todo)}] {os.path.basename(j.out_dir)}", end=" ", flush=True)
        train(j)


if __name__ == "__main__":
    main()
