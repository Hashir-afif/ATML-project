"""Fine-tuned-backbone comparison (DomainBed-style: ResNet trained end to end, 5000 steps).

Hyperparameters are NOT re-tuned here (too expensive): each method reuses the settings chosen on
source val in the frozen-backbone stage (results/final/selected_configs.json). Runs are resumable
and can be split across machines / Kaggle accounts with --shard / --num_shards.

    python -u scripts/finetune_sweep.py --seeds 0                                  # tonight's pilot
    python -u scripts/finetune_sweep.py --shard 2 --num_shards 5                   # 1/5 of the full grid
    python scripts/aggregate.py --results results/finetune_resnet18                 # table
    python -u scripts/finetune_sweep.py --dataset officehome --methods erm tgp supcon_hard l2rw tgp_shuffled         --configs configs/finetune_configs.json --shard 0 --num_shards 5             # Office-Home grid
"""
import argparse
import json
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from tgp.system import keep_awake  # noqa: E402
from tgp.train import METHODS, get_args, run_dir, train  # noqa: E402

TARGET_ORDERS = {  # most informative (hardest) folds first
    "pacs": ["sketch", "cartoon", "art_painting", "photo"],
    "officehome": ["clipart", "art", "product", "real_world"],
}
TARGET_ORDER = TARGET_ORDERS["pacs"]
METHOD_ORDER = ["erm", "tgp", "supcon_hard", "l2rw", "tgp_shuffled", "supcon", "pcl", "tgp_samedomain"]
CORE_METHODS = ["erm", "tgp", "supcon_hard", "l2rw", "tgp_shuffled"]  # Office-Home grid


def default_out_dir(dataset, arch, finetune):
    base = "finetune" if dataset == "pacs" else dataset  # keeps the existing PACS folder name
    return f"results/{base}_{arch}" + ("_layer4" if finetune == "layer4" else "")


def config_args(cfg):
    return [a for k, v in cfg.items() for a in (f"--{k}", str(v))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="pacs", choices=list(TARGET_ORDERS))
    ap.add_argument("--arch", default="resnet18", choices=["resnet18", "resnet50"])
    ap.add_argument("--finetune", default="all", choices=["all", "layer4"])
    ap.add_argument("--methods", nargs="+", default=METHOD_ORDER)
    ap.add_argument("--targets", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--configs", default="results/final/selected_configs.json")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    args = ap.parse_args()
    keep_awake()
    assert set(args.methods) <= set(METHODS), set(args.methods) - set(METHODS)
    out_dir = args.out_dir or default_out_dir(args.dataset, args.arch, args.finetune)
    args.targets = args.targets or TARGET_ORDERS[args.dataset]
    chosen = json.load(open(args.configs))

    runs = [(s, t, m) for s in args.seeds for t in args.targets for m in args.methods]  # seed-major
    mine = runs[args.shard::args.num_shards]
    print(f"shard {args.shard}/{args.num_shards}: {len(mine)}/{len(runs)} runs -> {out_dir}", flush=True)
    failed = []
    for seed, target, method in mine:
        if method not in chosen:
            print(f"SKIP {method}: no selected config in {args.configs}", flush=True)
            continue
        argv = ["--method", method, "--dataset", args.dataset, "--target", target, "--seed", str(seed), "--backbone", args.arch,
                "--finetune", args.finetune, "--steps", str(args.steps), "--eval_every", str(args.eval_every),
                "--out_dir", out_dir, "--diag_every", "50"] + config_args(chosen[method])
        a = get_args(argv)
        if os.path.exists(os.path.join(run_dir(a), "result.json")):
            continue
        try:
            train(a)
        except Exception:
            failed.append(" ".join(argv))
            print("RUN FAILED: " + " ".join(argv) + "\n" + traceback.format_exc(), flush=True)
    print(f"finetune sweep done, failed runs: {len(failed)}", flush=True)


if __name__ == "__main__":
    main()
