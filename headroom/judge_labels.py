"""Does TGP learn its judge's labels? Wrong labels ONLY on the judge pairs: 0, 20 and 40%. Fixed on 25 December 2026, before any run.

    python -m headroom.judge_labels shp [--smoke | --summary]        results: headroom/results_judge/shp/

Training labels are clean, and again 40% flipped. For each: tgp (judge_transfer) and judge_only (trained only on the judge pairs) at
every judge level; random, uniform and all once, because they do not use the judge's labels. 'uniform' trains on the same pairs as tgp
and random; 'all' also trains on the reserved pairs, with the TRAINING noise level. 5 seeds, every domain held out in turn.

Learning rate: tuned for every method, level, target and seed on the held-out pairs of the source domains, which carry the training
noise level. If the best rate is at the edge of the grid, the grid is extended step by step for as long as the new rate is strictly
better (at most 4 steps). At equal accuracy the rate closest to 0.03 wins: for very low rates a linear model's ranking stops changing.

Prediction: tgp gets worse as the judge's labels get worse, and tracks judge_only.
"""
import argparse
import math
import os
import time

import numpy as np
import pandas as pd
import torch
from scipy import stats

from . import core, data
from .core import Run
from .experiments import SEEDS, load_bank, save, train_chunks
from .tuned import GRID, source_val

OUT = os.path.join(data.HERE, "results_judge")
TRAIN_Q, JUDGE_Q = (0.0, 0.4), (0.0, 0.2, 0.4)
DOWN, UP = [3e-4, 1e-4, 3e-5, 1e-5], [5.0, 10.0, 20.0, 50.0]
NAMES = {"judge_transfer": "tgp", "judge_only": "judge_only", "random": "random", "uniform": "uniform", "all": "all"}


def cells():
    """(method, training noise, judge noise)"""
    return [(m, q, jq) for q in TRAIN_Q for m in ("judge_transfer", "judge_only") for jq in JUDGE_Q] + [
        (m, q, None) for q in TRAIN_Q for m in ("random", "uniform", "all")]


def better(new, old):
    """new / old = (validation accuracy, rate, ...)"""
    if new[0] != old[0]:
        return new[0] > old[0]
    return abs(math.log(new[1] / 0.03)) < abs(math.log(old[1] / 0.03))


def tune(bank, specs, steps, size, evaluate=source_val, chunks=train_chunks):
    """specs: {key: function lr -> Run}. Returns {key: (validation accuracy, rate, Run, weights, skipped, still at the edge?)}."""
    best = {}

    def attempt(todo):
        """todo: [(key, rate)]. Returns the keys whose best rate changed."""
        won = set()
        runs = [specs[k](lr) for k, lr in todo]
        for (k, lr), (r, w, skipped) in zip(todo, chunks(bank, runs, steps, size)):
            new = (evaluate(bank, r, w), lr, r, w.clone(), skipped)
            if k not in best or better(new, best[k]):
                best[k] = new
                won.add(k)
        return won
    attempt([(k, lr) for k in specs for lr in GRID])
    low, high = ({k for k in specs if best[k][1] == e} for e in (GRID[0], GRID[-1]))
    for down, up in zip(DOWN, UP):
        if not low and not high:
            break
        won = attempt([(k, down) for k in sorted(low, key=str)] + [(k, up) for k in sorted(high, key=str)])
        low, high = low & won, high & won
    return {k: (*b, k in low or k in high) for k, b in best.items()}


def run(name, device, smoke, size):
    out = os.path.join(OUT, "smoke" if smoke else "", name)
    os.makedirs(out, exist_ok=True)
    bank = load_bank(name, device, smoke)
    for s in SEEDS[:2] if smoke else SEEDS:
        path = os.path.join(out, f"runs_seed{s}.csv")
        if os.path.exists(path):
            continue
        t0 = time.time()
        keys = [(t, *c) for t in range(len(bank.domains)) for c in cells()]
        specs = {k: (lambda lr, k=k: Run(k[1], k[0], lr, q=k[2], data_seed=s, train_seed=s, judge_q=k[3])) for k in keys}
        chosen = tune(bank, specs, 50 if smoke else core.STEPS, size)
        pred = {k: core.correct(bank, b[3][None], bank.target_rows(k[0], "train", test=True))[0] for k, b in chosen.items()}
        rows = []
        for (t, m, q, jq), (val, lr, _, _, skipped, edge) in chosen.items():
            twin = pred.get((t, "judge_only", q, jq)) if m == "judge_transfer" else None
            rows.append({"dataset": name, "target": bank.domains[t], "seed": s, "method": NAMES[m], "train_flips": q,
                         "judge_flips": np.nan if jq is None else jq, "lr": lr, "at_edge": edge, "val_acc": 100 * val,
                         "acc": 100 * pred[t, m, q, jq].mean().item(), "n_test": len(pred[t, m, q, jq]), "skipped_steps": int(skipped),
                         "same_answer_as_judge_only": np.nan if twin is None else 100 * (pred[t, m, q, jq] == twin).float().mean().item()})
        save(rows, path)
        print(f"judge labels {name} seed {s}: {time.time() - t0:.0f} s", flush=True)
    summary(out)


def summary(out):
    paths = [os.path.join(out, f"runs_seed{s}.csv") for s in SEEDS]
    df = pd.concat([pd.read_csv(p) for p in paths if os.path.exists(p)])
    df["judge_flips"] = df["judge_flips"].fillna(-1)
    print(f"{df['dataset'].iloc[0]}: target accuracy, {df['seed'].nunique()} seeds, {df['target'].nunique()} targets; tuned rates still at an edge: "
          f"{int(df['at_edge'].sum())} of {len(df)}")
    per = df.groupby(["train_flips", "method", "judge_flips", "target"])["acc"].mean()  # seeds first; targets are the samples

    def get(q, m, jq):
        return per.loc[q, m, jq if m in ("tgp", "judge_only") else -1]

    def line(label, a, b):
        d = (a - b).values
        half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
        print(f"  {label:<34} {d.mean():+.2f} [{d.mean() - half:+.2f}, {d.mean() + half:+.2f}]")
    for q in TRAIN_Q:
        print(f"\ntraining labels {100 * q:.0f}% flipped\n{'judge flips':<14}" + "".join(f"{m:>12}" for m in NAMES.values()) + "   same answer as judge_only")
        for jq in JUDGE_Q:
            same = df[(df.method == "tgp") & (df.train_flips == q) & (df.judge_flips == jq)]["same_answer_as_judge_only"].mean()
            print(f"{100 * jq:>4.0f}%" + " " * 9 + "".join(f"{get(q, m, jq).mean():>12.2f}" for m in NAMES.values()) + f"   {same:.1f}%")
        print("planned comparisons, 95% t-interval over targets")
        for m in ("tgp", "judge_only"):
            for jq in JUDGE_Q[1:]:
                line(f"{m}: judge {100 * jq:.0f}% - judge 0%", get(q, m, jq), get(q, m, 0.0))
        for jq in JUDGE_Q:
            line(f"tgp - judge_only, judge {100 * jq:.0f}%", get(q, "tgp", jq), get(q, "judge_only", jq))
            line(f"tgp - random, judge {100 * jq:.0f}%", get(q, "tgp", jq), get(q, "random", jq))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=["shp", "hh"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--size", type=int, default=240)
    a = ap.parse_args()
    if a.summary:
        summary(os.path.join(OUT, "smoke" if a.smoke else "", a.name))
    else:
        run(a.name, a.device, a.smoke, a.size)
