"""Summarise results/: test accuracy (at best source-val step) per held-out domain,
mean and worst-domain accuracy, seed std, and scoring overhead.

    python scripts/aggregate.py [--results results] [--metric test_at_best_val]
"""
import argparse
import glob
import json
import os

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--metric", default="test_at_best_val", choices=["test_at_best_val", "final_test", "best_val"])
args = ap.parse_args()

rows = []
for path in glob.glob(os.path.join(args.results, "*", "*", "seed*", "result.json")):
    r = json.load(open(path))
    method, target, seed = path.replace("\\", "/").split("/")[-4:-1]
    row = {"method": method, "target": target, "seed": seed, "acc": 100 * r[args.metric],
           "ms_step": r["ms_per_step"], "ms_score": r["ms_scoring_per_scored_step"]}
    row.update(r.get("diag_summary", {}))
    rows.append(row)
if not rows:
    raise SystemExit(f"no results under {args.results}/")
df = pd.DataFrame(rows)

# Per seed: mean and worst over held-out domains; then mean/std over seeds.
per_dom = df.pivot_table(index="method", columns="target", values="acc", aggfunc="mean")
per_seed = df.groupby(["method", "seed"]).agg(avg=("acc", "mean"), worst=("acc", "min"), n=("acc", "size"))
summary = per_seed.groupby("method").agg(avg=("avg", "mean"), avg_std=("avg", "std"),
                                         worst=("worst", "mean"), seeds=("n", "size"))
summary = per_dom.join(summary)
summary["ms/step"] = df.groupby("method")["ms_step"].mean()
summary["ms score"] = df.groupby("method")["ms_score"].mean()
pd.set_option("display.width", 200)
print(f"metric: {args.metric}  (accuracy %, std over seeds)")
print(summary.round(2).sort_values("avg", ascending=False).to_string())

diag_cols = [c for c in ["frac_positive_utility", "spearman_utility_vs_hardness"] if c in df]
if diag_cols:
    print("\nTGP pair diagnostics (mean over runs):")
    print(df.dropna(subset=diag_cols).groupby("method")[diag_cols].mean().round(3).to_string())
