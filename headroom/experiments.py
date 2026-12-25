"""E1 (added noise), E2 (natural noise) and E3 (the source-only predictor). Finished parts are skipped on a restart.

    python -m headroom.experiments shp            # everything: learning rate, E1 + E3, E2 + E3
    python -m headroom.experiments shp --smoke    # 200 pairs per domain, 50 steps, separate output folder
"""
import argparse
import itertools
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from . import core, data, features
from .core import METHODS, Bank, Run

LEVELS = [0.0, 0.1, 0.2, 0.3, 0.35, 0.4]
SEEDS = [0, 1, 2, 3, 4]
LRS = [0.1, 0.5, 2.0]
N_BOOT, LOWER = 1000, 0.10  # one-sided 90% lower bound
OUT = os.environ.get("HEADROOM_OUT", os.path.join(data.HERE, "results"))


def load_bank(name, device, smoke=False):
    df = data.load(name)
    blob = torch.load(os.path.join(data.CACHE, f"{name}_features.pt"))
    assert len(blob["chosen"]) == len(df)
    c, j = blob["chosen"], blob["rejected"]
    if smoke:
        keep = np.sort(np.concatenate([data.rng_for("smoke", *k).permutation(g)[:200] for k, g in
                                       df.groupby(["domain", "split", data.band_of(df["ratio"].values)]).indices.items()]))
        df, c, j = df.iloc[keep], c[keep], j[keep]
    return Bank(blob["features"], c, j, df["domain"].tolist(), df["split"], df["group"], df["ratio"], name, device)


def train_chunks(bank, runs, steps, size):
    for i in range(0, len(runs), size):
        W, skipped = core.train(bank, runs[i:i + size], steps=steps)
        yield from zip(runs[i:i + size], W, skipped.tolist())


def save(rows, path):
    pd.DataFrame(rows).to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)


def choose_lr(bank, steps, size, path):
    """Per target, for method 'all' only: best mean accuracy on the held-out pairs of its SOURCE domains, original labels."""
    if not os.path.exists(path):
        runs = [Run("all", t, lr, train_seed=s) for t in range(len(bank.domains)) for lr in LRS for s in SEEDS]
        rows = []
        for r, w, _ in train_chunks(bank, runs, steps, size):
            for d in core.sources_of(bank, r):
                val = np.flatnonzero((bank.dom == d) & (bank.split == "heldout"))
                rows.append({"target": bank.domains[r.target], "lr": r.lr, "seed": r.train_seed, "source": bank.domains[d],
                             "val_acc": 100 * core.correct(bank, w[None], val).mean().item()})
        save(rows, path)
    t = pd.read_csv(path).groupby(["target", "lr"])["val_acc"].mean().unstack()
    print("source-validation accuracy by learning rate:\n" + t.round(2).to_string(), flush=True)
    best = t.idxmax(axis=1).to_dict()
    if any(v in (LRS[0], LRS[-1]) for v in best.values()):
        print(f"NOTE: the edge of the learning-rate grid was chosen for some targets: {best}")
    return best


def gate(bank, name, lrs, steps, size, path, need=55.0):
    """Accuracy of 'all' with the original labels on every target, next to 'the longer response wins'."""
    if not os.path.exists(path):
        df = data.load(name)
        longer = np.sign(df["chosen"].str.len().values - df["rejected"].str.len().values) / 2 + 0.5
        runs = [Run("all", t, lrs[bank.domains[t]], data_seed=s, train_seed=s) for t in range(len(bank.domains)) for s in SEEDS]
        rows = []
        for r, w, _ in train_chunks(bank, runs, steps, size):
            test = bank.target_rows(r.target, "train", test=True)
            rows.append({"target": bank.domains[r.target], "all": 100 * core.correct(bank, w[None], test).mean().item(),
                         "longer wins": 100 * longer[test].mean() if len(longer) == len(bank.dom) else np.nan, "n_test": len(test)})
        save(rows, path)
    t = pd.read_csv(path).groupby("target").mean()
    print("accuracy of 'all', original labels:\n" + t.round(2).to_string() + f"\nmean {t['all'].mean():.2f}", flush=True)
    return t["all"].mean() >= need


def main_runs(bank, exp, levels, seed, lrs, steps, size, path):
    """All methods, tested on half B of the target with clean labels."""
    if os.path.exists(path):
        return
    runs = [make(exp, m, t, lrs[bank.domains[t]], lv, seed, seed) for lv in levels for t in range(len(bank.domains)) for m in METHODS]
    rows = []
    for r, w, skipped in train_chunks(bank, runs, steps, size):
        test = bank.target_rows(r.target, r.pool, test=True)
        ok = core.correct(bank, w[None], test)[0]
        rows.append({"dataset": bank.name, "exp": exp, "target": bank.domains[r.target], "level": level_of(exp, r), "seed": seed,
                     "method": r.method, "lr": r.lr, "acc": 100 * ok.mean().item(), "n_test": len(test),
                     "n_train": sum(map(len, core.pool_lists(bank, r))), "skipped_steps": int(skipped)})
    save(rows, path)


def make(exp, method, target, lr, level, data_seed, train_seed, skip=None):
    extra = {"q": level} if exp == "E1" else {"pool": level}
    return Run(method, target, lr, data_seed=data_seed, train_seed=train_seed, skip=skip, **extra)


def level_of(exp, r):
    return r.q if exp == "E1" else r.pool


def bootstrap(bank, rows, diffs, rng_key):
    """Prompt bootstrap of the mean paired difference. diffs [R, n] -> [R, N_BOOT]."""
    g, idx = np.unique(bank.group[rows], return_inverse=True)
    idx = torch.from_numpy(idx).to(bank.device)
    sums = torch.zeros(len(diffs), len(g), device=bank.device).index_add_(1, idx, diffs)
    n = torch.bincount(idx, minlength=len(g)).float()
    draw = data.rng_for("boot", *rng_key).multinomial(len(g), np.full(len(g), 1 / len(g)), size=N_BOOT)
    c = torch.from_numpy(draw.astype(np.float32)).to(bank.device)
    return (sums @ c.T) / (c @ n)[None]


def predictor(bank, exp, levels, data_seed, lrs, steps, size, path):
    """E3: gain of filter over all, estimated on each source S left out of training, with S's own (noisy) labels."""
    if os.path.exists(path):
        return
    D = range(len(bank.domains))
    cells = [(lv, t, s, ts) for lv in levels for t, s in itertools.permutations(D, 2) for ts in SEEDS]
    # a model trained without T and S serves both (T, S) and (S, T) when their learning rates agree
    def spec(m, lv, t, s, ts):
        return make(exp, m, min(t, s), lrs[bank.domains[t]], lv, data_seed, ts, skip=max(t, s))
    runs = list(dict.fromkeys(spec(m, *c) for c in cells for m in ("all", "filter")))
    W = {r: w for r, w, _ in train_chunks(bank, runs, steps, size)}
    score_predictor(bank, exp, levels, data_seed, lambda *c: W[spec(*c)], path)


def score_predictor(bank, exp, levels, data_seed, weights, path):
    """Score weights(method, level, target, source, train_seed) on each left-out source domain and save the predictions."""
    D = range(len(bank.domains))
    rows, boots = [], {}
    for lv in levels:
        q = lv if exp == "E1" else 0.0
        for s in D:
            ev = bank.source_eval_rows(s, "train" if exp == "E1" else lv)
            todo = [(t, ts) for t in D if t != s for ts in SEEDS]
            a, f = (core.correct(bank, torch.stack([weights(m, lv, t, s, ts) for t, ts in todo]), ev, bank.signs(q, data_seed))
                    for m in ("all", "filter"))
            b = 100 * bootstrap(bank, ev, f - a, (bank.name, exp, str(lv), s, data_seed))
            for (t, ts), x, y, bo in zip(todo, a, f, b):
                rows.append({"dataset": bank.name, "exp": exp, "level": lv, "data_seed": data_seed, "train_seed": ts, "target": bank.domains[t],
                             "source": bank.domains[s], "diff": 100 * (y - x).mean().item(), "n": len(ev), "acc_all_noisy": 100 * x.mean().item()})
                boots.setdefault((lv, t, ts), []).append(bo)
    lower = {k: torch.quantile(torch.stack(v).mean(0), LOWER).item() for k, v in boots.items()}
    for r in rows:
        r["lower_bound"] = lower[r["level"], bank.domains.index(r["target"]), r["train_seed"]]
    save(rows, path)


def run(name, device, smoke=False, size=240, only=("E1", "E2")):
    out = os.path.join(OUT, "smoke" if smoke else "", name)
    os.makedirs(out, exist_ok=True)
    steps = 50 if smoke else core.STEPS
    bank = load_bank(name, device, smoke)
    print(f"{name}: {len(bank.dom)} pairs, {bank.X.shape[1]} features, domains {bank.domains}, {device}", flush=True)
    lrs = choose_lr(bank, steps, size, os.path.join(out, "lr.csv"))
    if not gate(bank, name, lrs, steps, size, os.path.join(out, "gate.csv")) and not smoke:
        raise SystemExit("STOP: 'all' is below 55% on average; the features are too weak to conclude anything")
    plan = [("E1", LEVELS, s) for s in SEEDS] if "E1" in only else []
    if name == "shp" and "E2" in only:
        plan += [("E2", list(data.BANDS), s) for s in SEEDS]
    for exp, levels, s in plan:
        t = time.time()
        main_runs(bank, exp, levels, s, lrs, steps, size, os.path.join(out, f"{exp}_runs_seed{s}.csv"))
        # E2 has no flips and 'all' / 'filter' do not use judges, so its predictor does not depend on the data seed
        if exp == "E1" or s == SEEDS[0]:
            predictor(bank, exp, levels, s, lrs, steps, size, os.path.join(out, f"{exp}_predictor_seed{s}.csv"))
        print(f"{name} {exp} seed {s}: {time.time() - t:.0f} s", flush=True)
    with open(os.path.join(out, "settings.json"), "w") as f:
        json.dump({"steps": steps, "batch": core.BATCH, "weight_decay": core.WEIGHT_DECAY, "lr": lrs, "levels": LEVELS, "seeds": SEEDS,
                   "model": features.MODEL, "revision": features.MODEL_REVISION, "torch": torch.__version__}, f, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=["shp", "hh"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--size", type=int, default=240, help="runs trained together")
    a = ap.parse_args()
    run(a.name, a.device, a.smoke, a.size)
