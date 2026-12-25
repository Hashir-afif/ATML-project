"""Cosine and reach of a perfect judge on the preference data, for the plot in WEIGHT_ON.md (branch weight-examples).

    python -m headroom.alignment shp        needs the tuned runs (python -m headroom.tuned shp); writes results_tuned/shp/points.json

Here every weighted item is one preference pair, i.e. one training EXAMPLE of a linear model. At steps 100, 500 and 1000 (12 steps each),
for the perfect judge at each noise level, target and seed, with its tuned learning rate:
  cosine   between the weighted batch gradient and the judge's gradient
  reach    |projection of the judge's gradient onto the span of the batch's gradients| / |judge's gradient|, the best possible cosine
gain = accuracy of perfect minus random weights in the tuned runs. Fixed on 25 December 2026, before any of these numbers.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from . import core
from .experiments import LEVELS, SEEDS, load_bank, make
from .tuned import OUT

AT, WIDTH = (100, 500, 1000), 12


def measure(w, res, d, G):
    """w, res [R, B]; d [R, B, D]; G [R, D]. Item i's gradient is -res_i d_i, the judge's is -G. Returns (cosine [R], reach [R])."""
    A, c = (res[..., None] * d).double(), G.double()
    g = torch.einsum("rb,rbd->rd", w.double(), A)
    cos = (g * c).sum(1) / (g.norm(dim=1) * c.norm(dim=1)).clamp_min(1e-30)
    lam, V = torch.linalg.eigh(A @ A.transpose(1, 2))
    b = torch.einsum("rbk,rb->rk", V, torch.einsum("rbd,rd->rb", A, c))
    ok = lam > 1e-9 * lam.max(1, keepdim=True).values
    proj = (torch.where(ok, b ** 2 / lam.clamp_min(1e-300), torch.zeros_like(b))).sum(1).sqrt()
    return cos, proj / c.norm(dim=1).clamp_min(1e-30)


def main(name, device, size):
    folder = os.path.join(OUT, name)
    df = pd.concat([pd.read_csv(os.path.join(folder, f"E1_runs_seed{s}.csv")) for s in SEEDS])
    bank = load_bank(name, device)
    lr = {(r.level, r.target, r.seed): r.lr for r in df[df.method == "perfect"].itertuples()}
    runs = [make("E1", "perfect", t, lr[lv, bank.domains[t], s], lv, s, s) for lv in LEVELS for t in range(len(bank.domains)) for s in SEEDS]
    got = {a: ([], []) for a in AT}
    for i in range(0, len(runs), size):
        part = {a: [] for a in AT}

        def watch(t, judged, w, res, d, G):
            for a in AT:
                if a <= t < a + WIDTH:
                    part[a].append(torch.stack(measure(w, res, d, G)).cpu())
        core.train(bank, runs[i:i + size], watch=watch)
        for a in AT:
            c, r = torch.stack(part[a]).mean(0)
            got[a][0].extend(c.tolist()), got[a][1].extend(r.tolist())
    acc = df.groupby(["level", "method"])["acc"].mean()
    q, points = np.array([r.q for r in runs]), []
    for lv in LEVELS:
        points.append({"dataset": name, "weight_on": "examples", "judge": f"perfect, {100 * lv:.0f}% flips", "gain": acc[lv, "perfect"] - acc[lv, "random"],
                       **{f"cosine_{a}": float(np.mean(np.array(got[a][0])[q == lv])) for a in AT}, **{f"reach_{a}": float(np.mean(np.array(got[a][1])[q == lv])) for a in AT}})
    print(pd.DataFrame(points).round(3).to_string(index=False))
    with open(os.path.join(folder, "points.json"), "w") as f:
        json.dump(points, f, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=["shp", "hh"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--size", type=int, default=30, help="runs trained together; the reach needs more memory than plain training")
    a = ap.parse_args()
    main(a.name, a.device, a.size)
