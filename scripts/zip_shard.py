"""Package one shard's fine-tuned runs into docs/results/finetune_shard_<k>.zip (same layout as Kaggle shards).

Refuses to write the zip if any of the shard's runs is missing.

    python scripts/zip_shard.py --shard 1
"""
import argparse
import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from finetune_sweep import METHOD_ORDER, TARGET_ORDERS, default_out_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--num_shards", type=int, default=5)
    ap.add_argument("--dataset", default="pacs", choices=list(TARGET_ORDERS))
    ap.add_argument("--methods", nargs="+", default=METHOD_ORDER, help="same list/order as the sweep used")
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--results", default=None)
    ap.add_argument("--name", default="finetune_shard", help="zip name prefix")
    ap.add_argument("--out", default=None, help="default docs/results/finetune_shard_<k>.zip")
    args = ap.parse_args()

    args.results = args.results or default_out_dir(args.dataset, "resnet18", "all")
    runs = [(s, t, m) for s in args.seeds for t in TARGET_ORDERS[args.dataset]
            for m in args.methods][args.shard::args.num_shards]
    dirs = [f"{args.results}/{m}/{t}/seed{s}" for s, t, m in runs]
    missing = [d for d in dirs if not os.path.exists(f"{d}/result.json")]
    if missing:
        sys.exit(f"not zipping: {len(missing)} of {len(runs)} runs missing:\n  " + "\n  ".join(missing))
    out = args.out or f"docs/results/{args.name}_{args.shard}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for d in dirs:
            for f in sorted(os.listdir(d)):
                z.write(f"{d}/{f}", f"{d}/{f}")
    print(f"wrote {out}: {len(runs)} runs")


if __name__ == "__main__":
    main()
