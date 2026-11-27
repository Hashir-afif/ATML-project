"""Run methods x target domains x seeds in one process, skipping runs that already exist.

Examples:
    python scripts/run_sweep.py                                   # all methods, 4 folds, seeds 0-2
    python scripts/run_sweep.py --methods erm tgp --seeds 0 --steps 500     # quick pilot
    python scripts/run_sweep.py --methods tgp --extra --lam 1.0 --tag lam1   # hyperparameter variant
    python scripts/run_sweep.py --shard 2 --num_shards 5          # this machine's 1/5 of the full sweep
Arguments after --extra are forwarded to tgp.train. --shard splits the full (method, target, seed)
run list round-robin across `--num_shards` workers (e.g. one per teammate's Kaggle account) so
everyone's `results/` directories merge with no filename collisions (see KAGGLE.md).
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
ap.add_argument("--shard", type=int, default=0, help="this worker's index, 0-based")
ap.add_argument("--num_shards", type=int, default=1, help="total number of workers splitting the sweep")
ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
args = ap.parse_args()
assert 0 <= args.shard < args.num_shards

runs = [(s, t, m) for s in args.seeds for t in args.targets for m in args.methods]
my_runs = runs[args.shard::args.num_shards]
print(f"shard {args.shard}/{args.num_shards}: {len(my_runs)}/{len(runs)} runs")

for seed, target, method in my_runs:
    run_args = get_args(["--method", method, "--target", target, "--seed", str(seed)] + args.extra)
    if not args.force and os.path.exists(os.path.join(run_dir(run_args), "result.json")):
        continue
    train(run_args)
