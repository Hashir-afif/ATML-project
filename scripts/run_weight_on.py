"""Pairs or examples: what does a judge have to weight before a perfect judge helps?   Plan: WEIGHT_ON.md

    python scripts/run_weight_on.py run --dataset pacs [--shard 0/2]       160 runs; finished runs are skipped
    python scripts/run_weight_on.py summary --dataset pacs
    python scripts/run_weight_on.py run --dataset pacs --dry

Fixed on 25 December 2026, before any run. Frozen features, lambda 1, seeds 0-4, all 4 targets, for each dataset:
  weight on    pairs (64 hardest cross-domain pairs, contrastive loss) or examples (the 64 images of the same two domains, cross-entropy)
  judge        perfect (as in the existing pair runs: PACS the whole labelled target half, Office-Home 128 images of the batch's classes),
               perfect_alt (the other judge size: PACS 128 random images, Office-Home the whole half), tgp (source judge), noise (random weights)
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tgp.data import DATASETS  # noqa: E402
from tgp.system import keep_awake  # noqa: E402
from tgp.train import ALIGN_AT, ALIGN_STEPS, get_args, run_dir, train  # noqa: E402

SEEDS, KINDS = range(5), ("pairs", "examples")
COMMON = ["--fix_sampling", "--probe_holdout", "0.2", "--probe_size", "128", "--denominator", "neg", "--oracle_split", "--lam", "1.0",
          "--floor", "0", "--clip", "3", "--log_alignment"]
DATA = {"pacs": ["--dataset", "pacs"], "officehome": ["--dataset", "officehome", "--classes_per_batch", "8"]}
ALT = {"pacs": ["--oracle_probe", "128"], "officehome": ["--oracle_full"]}
JUDGES = {"perfect": ["--method", "oracle", "--oracle_mix", "1"], "perfect_alt": ["--method", "oracle", "--oracle_mix", "1"],
          "tgp": ["--method", "tgp"], "noise": ["--method", "oracle", "--oracle_mix", "0"]}


def build(dataset, base, features=None):
    out = []
    for s in SEEDS:
        for t in DATASETS[dataset]["domains"]:
            for k in KINDS:
                for j, flags in JUDGES.items():
                    out.append(get_args([*flags, *(ALT[dataset] if j == "perfect_alt" else []), *DATA[dataset], *COMMON, "--weight_on", k, "--target", t, "--seed",
                                         str(s), "--out_dir", os.path.join(base, dataset, f"{k}__{j}"), *(["--features", features] if features else [])]))
    return out


def load(folder):
    runs = {}
    for p in glob.glob(os.path.join(folder, "*", "*", "*", "seed*", "result.json")):
        with open(p) as f:
            r = json.load(f)
        runs.setdefault(os.path.relpath(p, folder).split(os.sep)[0], {})[(r["config"]["target"], r["config"]["seed"])] = r
    return runs


def interval(d):
    d = np.asarray(d, dtype=float)
    if len(d) < 2:
        return "needs at least 2 complete seeds"
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
    return f"{d.mean():+.2f} [{d.mean() - half:+.2f}, {d.mean() + half:+.2f}], {len(d)} seeds"


def aligned(runs, col):
    """Mean over runs at each checkpoint. col 1 = cosine, 2 = reach."""
    return [np.nanmean([x[col] for r in runs.values() for x in r.get("alignment", []) if s <= x[0] < s + ALIGN_STEPS] or [np.nan]) for s in ALIGN_AT]


def summary(dataset, base, earlier=None):
    runs, targets = load(os.path.join(base, dataset)), DATASETS[dataset]["domains"]
    acc = {n: {s: 100 * np.mean([rs[(t, s)]["test_at_best_val"] for t in targets]) for s in SEEDS if all((t, s) in rs for t in targets)}
           for n, rs in runs.items()}
    names = [f"{k}__{j}" for k in KINDS for j in JUDGES]
    print(f"{dataset}: target accuracy on half of the target, lambda 1, {sum(map(len, runs.values()))}/160 runs\n")
    print(f"{'weighted, judge':<24}" + "".join(f"{t[:10]:>12}" for t in targets) + f"{'avg':>8}{'seeds':>7}")
    for n in names:
        v = acc.get(n, {})
        print(f"{n:<24}" + ("".join(f"{100 * np.mean([runs[n][(t, s)]['test_at_best_val'] for s in v]):>12.2f}" for t in targets)
                            + f"{np.mean(list(v.values())):>8.2f}{len(v):>7}" if v else "  no complete seed yet"))

    def gain(kind, judge):
        a, b = acc.get(f"{kind}__{judge}", {}), acc.get(f"{kind}__noise", {})
        return {s: a[s] - b[s] for s in sorted(set(a) & set(b))}
    points = []
    for j, label in (("perfect", "MAIN COMPARISON"), ("perfect_alt", "other judge size"), ("tgp", "source judge")):
        g = {k: gain(k, j) for k in KINDS}
        both = sorted(set(g["pairs"]) & set(g["examples"]))
        print(f"\n{label}: {j} - noise, paired by seed, 95% t-interval")
        for k in KINDS:
            print(f"  {k:<22} {interval(list(g[k].values()))}")
            n = f"{k}__{j}"
            if n in runs and g[k]:
                points.append({"dataset": dataset, "weight_on": k, "judge": j, "gain": float(np.mean(list(g[k].values()))),
                               **{f"cosine_{s}": c for s, c in zip(ALIGN_AT, aligned(runs[n], 1))}, **{f"reach_{s}": c for s, c in zip(ALIGN_AT, aligned(runs[n], 2))}})
        print(f"  {'examples minus pairs':<22} {interval([g['examples'][s] - g['pairs'][s] for s in both])}")
    for col, title in ((1, "cosine between the weighted gradient and the judge gradient"), (2, "reach: the best cosine any weights could give")):
        print(f"\n{title}, by step\n{'':<24}" + "".join(f"{s:>9}" for s in ALIGN_AT))
        for n in names:
            if n in runs:
                print(f"{n:<24}" + "".join(f"{x:>9.3f}" for x in aligned(runs[n], col)))
    for pair in filter(None, (earlier or "").split(",")):  # name here=folder of the earlier run: logging must not change training
        n, folder = pair.split("=")
        old = {(r["config"]["target"], r["config"]["seed"]): r for p in glob.glob(os.path.join(folder, "*", "*", "seed*", "result.json")) for r in [json.load(open(p))]}
        print(f"\n{n}: accuracy identical to {os.path.basename(folder)} in {sum(old[k]['test_at_best_val'] == r['test_at_best_val'] for k, r in runs.get(n, {}).items() if k in old)}"
              f" of {len(set(old) & set(runs.get(n, {})))} runs", end="")
    print()
    with open(os.path.join(base, f"points_{dataset}.json"), "w") as f:
        json.dump(points, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["run", "summary"])
    ap.add_argument("--dataset", choices=list(DATA), required=True)
    ap.add_argument("--base", default="results/weight_on")
    ap.add_argument("--features", default=None)
    ap.add_argument("--earlier", default=None, help="summary: name=folder,... of earlier runs that must match")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--steps", type=int, default=3000, help="only for smoke tests")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    if a.what == "summary":
        return summary(a.dataset, a.base, a.earlier)
    i, n = map(int, a.shard.split("/"))
    jobs = build(a.dataset, a.base, a.features)[i::n]
    for j in jobs:
        j.steps, j.eval_every, j.device = a.steps, min(j.eval_every, a.steps), a.device or j.device
    todo = [j for j in jobs if not os.path.exists(os.path.join(run_dir(j), "result.json"))]
    print(f"weight_on {a.dataset}: {len(jobs)} runs in this shard, {len(todo)} still to do", flush=True)
    if a.dry:
        return
    keep_awake()
    for k, j in enumerate(todo, 1):
        if os.path.exists(os.path.join(ROOT, "PAUSE")):
            print(f"PAUSE file found: stopping before run {k}/{len(todo)}", flush=True)
            sys.exit(3)
        print(f"[{k}/{len(todo)}] {os.path.basename(j.out_dir)}", end=" ", flush=True)
        train(j)


if __name__ == "__main__":
    main()
