"""Hyperparameter search selected on SOURCE VAL only (never test), seed 0, all 4 folds.

Writes each config's runs under results/hsweep/<method>_<tag>/<target>/seed0/, then prints a
table ranked by avg best_val (source-val accuracy at its own best step, averaged over the 4
held-out-domain folds -- this is a selection criterion, not a result).

    python scripts/hparam_sweep.py --stage lam        # lambda for supcon/supcon_hard/pcl/tgp
    python scripts/hparam_sweep.py --stage tgp_grid    # floor x clip x lam joint grid for tgp
    python scripts/hparam_sweep.py --stage score_every  # scoring frequency for tgp
    python scripts/hparam_sweep.py --report            # just print the table of what's run so far
"""
import argparse
import itertools
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from tgp.data import DOMAINS  # noqa: E402
from tgp.train import get_args, run_dir, train  # noqa: E402

HDIR = os.path.join("results", "hsweep")


def tag_str(extra):
    return "_".join(f"{k.lstrip('-')}{v}" for k, v in zip(extra[::2], extra[1::2])).replace(".", "p")


def run_config(method, extra, targets=DOMAINS, seed=0):
    tag = tag_str(extra)
    for target in targets:
        run_args = get_args(["--method", method, "--target", target, "--seed", str(seed),
                             "--out_dir", HDIR, "--tag", tag] + extra)
        if os.path.exists(os.path.join(run_dir(run_args), "result.json")):
            continue
        train(run_args)
    return tag


def collect(method_prefix):
    rows = []
    base = os.path.join(HDIR)
    if not os.path.isdir(base):
        return rows
    for name in os.listdir(base):
        if not name.startswith(method_prefix):
            continue
        vals = []
        for target in DOMAINS:
            p = os.path.join(base, name, target, "seed0", "result.json")
            if os.path.exists(p):
                vals.append(json.load(open(p))["best_val"])
        if len(vals) == len(DOMAINS):
            rows.append((name, 100 * sum(vals) / len(vals), 100 * min(vals)))
    return sorted(rows, key=lambda r: -r[1])


def report(prefixes):
    for prefix in prefixes:
        print(f"\n== {prefix} ==  (source-val accuracy %, selection only)")
        for name, avg, worst in collect(prefix):
            print(f"  {name:45s} avg_val={avg:6.2f}  worst_val={worst:6.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["lam", "tgp_grid", "score_every"], default=None)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()

    if args.stage == "lam":
        for method in ["supcon", "supcon_hard", "pcl", "tgp"]:
            for lam in [0.25, 0.5, 1.0, 2.0]:
                run_config(method, ["--lam", str(lam)])
        report(["supcon_lam", "supcon_hard_lam", "pcl_lam", "tgp_lam"])

    elif args.stage == "tgp_grid":
        for lam, floor, clip in itertools.product([0.5, 1.0], [0.0, 0.2], [3.0, 5.0]):
            run_config("tgp", ["--lam", str(lam), "--floor", str(floor), "--clip", str(clip)])
        report(["tgp_lam"])

    elif args.stage == "score_every":
        for se in [1, 2, 4]:
            run_config("tgp", ["--score_every", str(se)])
        report(["tgp_score_every"])

    if args.report or args.stage is None:
        report(["supcon_lam", "supcon_hard_lam", "pcl_lam", "tgp_lam", "tgp_score_every"])
