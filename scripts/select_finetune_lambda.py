"""Choose lambda for fine-tuning on SOURCE VAL only, and write configs/finetune_configs.json.

Compares, for each checked method, the pilot runs (frozen-stage lambda, results/finetune_resnet18)
with the lambda-check runs (results/finetune_lam0p1), both seed 0 over the 4 folds. Keeps the lambda
with higher mean source-val accuracy (ties keep the frozen-stage value). Target accuracy is printed
for information only and is not used to choose.

If a new lambda wins, the old seed-0 runs of that method (and of TGP's ablations, which inherit TGP's
lambda) are moved to results/finetune_resnet18_superseded/, the new runs are copied in, and the
script lists the seed-0 runs that still need running.

    python scripts/select_finetune_lambda.py --methods tgp supcon_hard
    python scripts/select_finetune_lambda.py --methods l2rw supcon pcl --base configs/finetune_configs.json
"""
import argparse
import glob
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
from tgp.data import DOMAINS  # noqa: E402

PILOT, CHECK, OLD = "results/finetune_resnet18", "results/finetune_lam0p1", "results/finetune_resnet18_superseded"
FOLLOWERS = {"tgp": ["tgp_shuffled", "tgp_samedomain"]}  # ablations use TGP's settings


def scores(root, method):
    rs = [json.load(open(p)) for p in glob.glob(f"{root}/{method}/*/seed0/result.json")]
    if len(rs) != len(DOMAINS):
        sys.exit(f"{root}/{method}: expected {len(DOMAINS)} seed-0 runs, found {len(rs)}")
    lam = rs[0]["config"]["lam"]
    return lam, 100 * sum(r["best_val"] for r in rs) / 4, 100 * sum(r["test_at_best_val"] for r in rs) / 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["tgp", "supcon_hard"])
    ap.add_argument("--base", default="configs/selected_configs.json", help="configs to start from")
    args = ap.parse_args()
    cfg = json.load(open(args.base))
    print(f"{'method':12s} {'lambda':>7s} {'source val':>11s} {'(target, info only)':>20s}")
    for m in args.methods:
        old, new = scores(PILOT, m), scores(CHECK, m)
        for lam, val, test in (old, new):
            print(f"{m:12s} {lam:7.2f} {val:11.2f} {test:20.2f}")
        if new[1] > old[1]:
            print(f"  -> {m}: switch to lambda {new[0]}")
            for k in [m] + FOLLOWERS.get(m, []):
                cfg[k] = dict(cfg[k], lam=new[0])
                src = os.path.join(PILOT, k)
                if os.path.isdir(src):
                    os.makedirs(OLD, exist_ok=True)
                    shutil.move(src, os.path.join(OLD, k))
            shutil.copytree(os.path.join(CHECK, m), os.path.join(PILOT, m))
        else:
            print(f"  -> {m}: keep lambda {old[0]}")
    with open("configs/finetune_configs.json", "w") as f:
        json.dump(cfg, f, indent=1)
    print("wrote configs/finetune_configs.json")
    todo = [k for k in cfg if len(glob.glob(f"{PILOT}/{k}/*/seed0/result.json")) < len(DOMAINS)]
    print("seed-0 runs still to do in the fine-tuned grid:", todo)


if __name__ == "__main__":
    main()
