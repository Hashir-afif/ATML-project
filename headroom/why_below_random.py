"""Why does TGP fall below random weights on broad Reddit data? Replays three methods of the finished Job C with their saved learning rates. Rules: GAP.md

    python -m headroom.why_below_random --data <shp14.pt> --runs <folder of Job C> --out results/gap/why
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from . import core
from .gap import interval
from .more_judges import Data, JRun, train

METHODS = ["tgp_unseen_8", "random", "all"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    D = Data(torch.load(a.data, weights_only=False), "cuda")
    b, saved = D.bank, [json.load(open(p)) for p in sorted(glob.glob(os.path.join(a.runs, "seed*.json")))]
    assert len(saved) == 30
    runs = [JRun(m, D.names.index(p["target"]), p["methods"][m]["lr"], p["seed"]) for p in saved for m in METHODS]
    W = torch.cat([train(D, runs[i:i + 45])[0] for i in range(0, len(runs), 45)])
    rows, worst = [], 0.0
    for i, p in enumerate(saved):
        w, t = dict(zip(METHODS, W[3 * i:3 * i + 3])), D.names.index(p["target"])
        test = b.target_rows(t, "train", test=True)
        used = np.concatenate(D.judge("tgp_unseen_8", t, p["seed"]))
        rest = np.setdiff1d(np.flatnonzero(D.is_judge), used)
        unit = b.inv_sigma(D.sources(t), "train")  # back to the space in which the model is trained
        v = {m: x / unit for m, x in w.items()}
        for m in METHODS:
            acc = 100 * core.correct(b, w[m][None], test).mean().item()
            worst = max(worst, abs(acc - p["methods"][m]["acc"]))

            def loss(r):
                return F.softplus(-(b.X[torch.from_numpy(r).cuda()] @ w[m])).mean().item()
            rows.append({"seed": p["seed"], "target": p["target"], "method": m, "acc": acc, "saved_acc": p["methods"][m]["acc"], "lr": p["methods"][m]["lr"],
                         "source_val": p["methods"][m]["source_val"], "judge_loss": loss(used), "other_judge_loss": loss(rest), "length": v[m].norm().item(),
                         "distance": ((v[m] - v["all"]).norm() / v["all"].norm()).item(), "one_minus_cosine": 1 - F.cosine_similarity(v[m], v["all"], dim=0).item()})
    import pandas as pd
    df = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "runs.csv"), index=False)
    print(f"{len(df)} replayed runs; largest difference to the saved accuracy: {worst:.3f} points" + ("" if worst <= 0.1 else "  <-- CHECK FAILED, do not use"))
    print(df.groupby("method")[["acc", "source_val", "lr", "judge_loss", "other_judge_loss", "length", "distance", "one_minus_cosine"]].mean().reindex(METHODS).round(4).to_string())
    ok = {}
    for c, sign, label in (("source_val", -1, "1 source-validation accuracy, points (predicted: lower)"), ("judge_loss", -1, "2 loss on the judge pairs (predicted: lower)"),
                           ("distance", 1, "3 distance from the 'all' model (predicted: larger)"), ("one_minus_cosine", 0, "secondary: 1 - cosine to the 'all' weights"),
                           ("other_judge_loss", 0, "secondary: loss on unused pairs of the judge subreddits")):
        x = df.pivot_table(index="target", columns="method", values=c)
        m, lo, hi = interval(x["tgp_unseen_8"] - x["random"])
        ok[c] = lo > 0 if sign > 0 else hi < 0
        print(f"  {label:<60} {m:+.4f} [{lo:+.4f}, {hi:+.4f}]" + (f"  {'as predicted' if ok[c] else 'NOT as predicted'}" if sign else ""))
    print("VERDICT:", "FAILED" if not ok["source_val"] else "consistent with all three predictions" if ok["judge_loss"] and ok["distance"] else "partly")


if __name__ == "__main__":
    main()
