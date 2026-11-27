"""Run methods x target domains x seeds in one process, skipping runs that already exist.

Examples:
    python scripts/run_sweep.py                                   # all methods, 4 folds, seeds 0-2
    python scripts/run_sweep.py --methods erm tgp --seeds 0 --steps 500     # quick pilot
    python scripts/run_sweep.py --methods tgp --extra --lam 1.0 --tag lam1   # hyperparameter variant
Arguments after --extra are forwarded to tgp.train.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from tgp.data import DOMAINS  # noqa: E402
from tgp.train import METHODS, get_args, run_dir, train  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--methods", nargs="+", default=METHODS)
ap.add_argument("--targets", nargs="+", default=DOMAINS)
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
ap.add_argument("--force", action="store_true")
ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
args = ap.parse_args()

for seed in args.seeds:
    for target in args.targets:
        for method in args.methods:
            run_args = get_args(["--method", method, "--target", target, "--seed", str(seed)] + args.extra)
            if not args.force and os.path.exists(os.path.join(run_dir(run_args), "result.json")):
                continue
            train(run_args)
