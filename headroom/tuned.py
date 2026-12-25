"""E1-E3 again, with the learning rate tuned for every method. Fixed on 25 December 2026, before any tuned result.

Why: the first grid {0.1, 0.5, 2.0} was tuned once, for 'all', on clean labels, and its lowest value won on every SHP
target. A follow-up showed that a lower rate helps 'all' most when labels are noisy, which inflates the gain of 'filter'.

Rule: GRID extends the first grid downwards. For every (target, method, noise level, seed) take the rate with the best mean
accuracy on the held-out pairs of the SOURCE domains, with their noisy labels (E2: their natural labels, all ratios).
Predictor models are tuned the same way without the target T AND without the domain S they are scored on.
Everything else is as in experiments.py. Results go to headroom/results_tuned/, in the same format.

    python -m headroom.tuned shp        then   HEADROOM_OUT=headroom/results_tuned python -m headroom.report shp
"""
import argparse
import itertools
import os
import time

import numpy as np
import torch

from . import core, data
from .core import METHODS
from .experiments import LEVELS, SEEDS, level_of, load_bank, make, save, score_predictor, train_chunks

GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.5, 2.0]
OUT = os.path.join(data.HERE, "results_tuned")


def source_val(bank, run, w):
    """Mean over the run's source domains of the accuracy on held-out pairs with their noisy labels."""
    sign = bank.signs(run.q, run.data_seed)
    return float(np.mean([core.correct(bank, w[None], np.flatnonzero((bank.dom == d) & (bank.split == "heldout")), sign).mean().item()
                          for d in core.sources_of(bank, run)]))


def tune(bank, variants, steps, size):
    """variants: {key: function lr -> Run}. Returns {key: (Run, weights, skipped)} for the best rate (ties: the lowest)."""
    jobs = [(k, f(lr)) for k, f in variants.items() for lr in GRID]
    best = {}
    for (k, _), (r, w, skipped) in zip(jobs, train_chunks(bank, [r for _, r in jobs], steps, size)):
        v = source_val(bank, r, w)
        if k not in best or v > best[k][0]:
            best[k] = (v, r, w.clone(), skipped)
    return {k: b[1:] for k, b in best.items()}


def main_runs(bank, exp, levels, seed, steps, size, path):
    if os.path.exists(path):
        return
    keys = [(lv, t, m) for lv in levels for t in range(len(bank.domains)) for m in METHODS]
    chosen = tune(bank, {k: (lambda lr, k=k: make(exp, k[2], k[1], lr, k[0], seed, seed)) for k in keys}, steps, size)
    rows = []
    for r, w, skipped in chosen.values():
        test = bank.target_rows(r.target, r.pool, test=True)
        rows.append({"dataset": bank.name, "exp": exp, "target": bank.domains[r.target], "level": level_of(exp, r), "seed": seed,
                     "method": r.method, "lr": r.lr, "acc": 100 * core.correct(bank, w[None], test).mean().item(), "n_test": len(test),
                     "n_train": sum(map(len, core.pool_lists(bank, r))), "skipped_steps": int(skipped)})
    save(rows, path)


def predictor(bank, exp, levels, data_seed, steps, size, path):
    """The rate is tuned with training seed = data seed, then reused for the other training seeds."""
    if os.path.exists(path):
        return
    pairs = list(itertools.combinations(range(len(bank.domains)), 2))  # neither domain is trained on or tuned on
    keys = [(m, lv, a, b) for lv in levels for a, b in pairs for m in ("all", "filter")]

    def spec(k, lr, ts):
        return make(exp, k[0], k[2], lr, k[1], data_seed, ts, skip=k[3])
    W, rest = {}, {}
    for k, (r, w, _) in tune(bank, {k: (lambda lr, k=k: spec(k, lr, data_seed)) for k in keys}, steps, size).items():
        W[k, data_seed] = w
        rest.update({spec(k, r.lr, ts): (k, ts) for ts in SEEDS if ts != data_seed})
    for r, w, _ in train_chunks(bank, list(rest), steps, size):
        W[rest[r]] = w
    score_predictor(bank, exp, levels, data_seed, lambda m, lv, t, s, ts: W[(m, lv, min(t, s), max(t, s)), ts], path)


def run(name, device, smoke=False, size=240):
    out = os.path.join(OUT, "smoke" if smoke else "", name)
    os.makedirs(out, exist_ok=True)
    steps = 50 if smoke else core.STEPS
    bank = load_bank(name, device, smoke)
    plan = [("E1", LEVELS, s) for s in SEEDS] + ([("E2", list(data.BANDS), s) for s in SEEDS] if name == "shp" else [])
    for exp, levels, s in plan:
        t = time.time()
        main_runs(bank, exp, levels, s, steps, size, os.path.join(out, f"{exp}_runs_seed{s}.csv"))
        if exp == "E1" or s == SEEDS[0]:
            predictor(bank, exp, levels, s, steps, size, os.path.join(out, f"{exp}_predictor_seed{s}.csv"))
        print(f"tuned {name} {exp} seed {s}: {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=["shp", "hh"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--size", type=int, default=240)
    a = ap.parse_args()
    run(a.name, a.device, a.smoke, a.size)
