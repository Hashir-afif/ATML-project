"""Jobs A and B of 26 December. Everything here was fixed on 25 December 2026, before any of these runs. Plan: DEC26.md

    python scripts/run_dec26.py run --job A --features_dir data --base results/dec26 [--shard 0/2] [--dry]       finished runs are skipped
    python scripts/run_dec26.py summary --job A --base results/dec26

Job A (PACS, 240 runs): is the gain of a perfect judge about classes?      Job B (PACS and Office-Home, 200 runs): does stronger weighting recover more?
Frozen features, seeds 0-4, all targets, judge = the whole labelled target half. Everything except 'random' and 'erm' uses target labels: analysis only.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tgp.data import DATASETS  # noqa: E402
from tgp.system import keep_awake  # noqa: E402
from tgp.train import get_args, run_dir, train  # noqa: E402

SEEDS, KINDS, LAMBDAS = range(5), ("pairs", "examples"), ("3", "10")
COMMON = ["--fix_sampling", "--probe_holdout", "0.2", "--probe_size", "128", "--denominator", "neg", "--oracle_split", "--floor", "0", "--clip", "3"]
DATA = {"pacs": ["--dataset", "pacs"], "officehome": ["--dataset", "officehome", "--classes_per_batch", "8", "--oracle_full"]}
PERFECT, RANDOM = ["--method", "oracle", "--oracle_mix", "1"], ["--method", "oracle", "--oracle_mix", "0"]
WEIGHTS = {"perfect": PERFECT, "random": RANDOM, "class_only": [*PERFECT, "--reweight", "class_only"],
           "within_class": [*PERFECT, "--reweight", "within_class"], "class_prior": [*PERFECT, "--reweight", "class_prior"]}


def variants(job):
    """[(dataset, name, flags)]"""
    if job == "A":
        return [("pacs", f"{k}__{w}", [*f, "--weight_on", k, "--lam", "1"]) for k in KINDS for w, f in WEIGHTS.items()] + [
            ("pacs", "erm", ["--method", "erm", "--lam", "1"]), ("pacs", "erm_prior", ["--method", "erm", "--lam", "1", "--reweight", "class_prior"])]
    return [(d, f"{w}__lam{lam}", [*f, "--weight_on", "examples", "--lam", lam]) for d in DATA for lam in LAMBDAS for w, f in (("perfect", PERFECT), ("random", RANDOM))] + [
        (d, "direct", ["--method", "erm_target", "--lam", "1"]) for d in DATA]


def build(job, base, features_dir="data"):
    out = []
    for s in SEEDS:
        for i in range(4):
            for d, name, flags in variants(job):
                out.append(get_args([*flags, *DATA[d], *COMMON, "--target", DATASETS[d]["domains"][i], "--seed", str(s), "--out_dir", os.path.join(base, job, d, name),
                                     "--features", os.path.join(features_dir, f"{d}_resnet18_feats.pt")]))
    return out


def load(job, base):
    """{(dataset, name): {(target, seed): result}}"""
    runs = {}
    for p in glob.glob(os.path.join(base, job, "*", "*", "*", "*", "seed*", "result.json")):
        with open(p) as f:
            r = json.load(f)
        d, name = os.path.relpath(p, os.path.join(base, job)).split(os.sep)[:2]
        runs.setdefault((d, name), {})[(r["config"]["target"], r["config"]["seed"])] = r
    return runs


def ordinary(r):
    return 100 * r["test_at_best_val"]


def balanced(r):
    c = r["test_by_class_at_best_val"]
    return 100 * float(np.mean([a / n for a, n in zip(c["correct"], c["images"]) if n]))


def per_seed(rs, targets, metric):
    """Mean over the targets, only for complete seeds."""
    return {s: float(np.mean([metric(rs[(t, s)]) for t in targets])) for s in SEEDS if rs and all((t, s) in rs for t in targets)}


def ci(d):
    d = np.asarray(d, dtype=float)
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5 if len(d) > 1 else float("nan")
    return d.mean() if len(d) else float("nan"), half


def text(d):
    m, h = ci(d)
    return f"{m:+.2f} [{m - h:+.2f}, {m + h:+.2f}]" if len(d) > 1 else "incomplete"


def paired(x, y):
    return [x[s] - y[s] for s in sorted(set(x) & set(y))]


def header(job, runs):
    want = build(job, "r")
    gpus = sorted({r.get("gpu", "?") for v in runs.values() for r in v.values()})
    print(f"JOB {job}: {sum(map(len, runs.values()))} of {len(want)} runs. GPU: {', '.join(gpus)}" + ("  <-- WARNING: mixed GPUs" if len(gpus) > 1 else ""))


def verdict_a(one, two, three, within):
    """The decision table of DEC26.md on the 95% intervals. Each argument: list of paired differences."""
    if min(map(len, (one, two, three, within))) < 2:
        return "incomplete"
    above = [m - h > 0 for m, h in map(ci, (one, two, three, within))]
    zero = ci(one)[0] - ci(one)[1] <= 0 <= ci(one)[0] + ci(one)[1]
    if above[0] and above[1]:
        return "STRONGER: knowing the class mix alone is enough to gain" if above[2] else "SUPPORTED: much of what the judge adds is about classes"
    if zero and above[3]:
        return "NOT SUPPORTED: the judge picks useful items within a class"
    return "UNCLEAR"


def summary_a(base):
    runs, T = load("A", base), DATASETS["pacs"]["domains"]
    header("A", runs)
    names = [n for _, n, _ in variants("A")]
    for label, metric in (("ordinary accuracy", ordinary), ("class-balanced accuracy", balanced)):
        acc = {n: per_seed(runs.get(("pacs", n)), T, metric) for n in names}
        one = {n: {t: per_seed(runs.get(("pacs", n)), [t], metric) for t in T} for n in names}
        print(f"\n=== {label}, half of the target domain, % ===\n{'':<24}" + "".join(f"{t[:10]:>12}" for t in T) + f"{'avg':>8}{'seeds':>7}")
        for n in names:
            print(f"{n:<24}" + "".join(f"{np.mean(list(one[n][t].values())) if one[n][t] else float('nan'):>12.2f}" for t in T)
                  + f"{np.mean(list(acc[n].values())) if acc[n] else float('nan'):>8.2f}{len(acc[n]):>7}")
        for k in (*KINDS, "erm"):
            pre = f"{k}__"
            rows = [("1 class_only - random", pre + "class_only", pre + "random"), ("2 perfect - within_class", pre + "perfect", pre + "within_class"),
                    ("3 class_prior - random", pre + "class_prior", pre + "random"), ("  within_class - random", pre + "within_class", pre + "random"),
                    ("  perfect - random", pre + "perfect", pre + "random")] if k != "erm" else [("  erm_prior - erm", "erm_prior", "erm")]
            print(f"\n{k}: paired by seed, 95% t-interval (numbered = main comparison)\n{'':<28}{'all targets':<24}" + "".join(f"{t:<24}" for t in T))
            for lab, a, b in rows:
                print(f"{lab:<28}{text(paired(acc[a], acc[b])):<24}" + "".join(f"{text(paired(one[a][t], one[b][t])):<24}" for t in T))
            if k != "erm":
                print(f"VERDICT, {k}, {label}{'' if metric is ordinary else ' (secondary)'}: "
                      + verdict_a(*[paired(acc[pre + a], acc[pre + b]) for a, b in (("class_only", "random"), ("perfect", "within_class"), ("class_prior", "random"), ("within_class", "random"))]))
    print("\nLargest single weight seen (steps 0, 10, 20, ...):")
    for n in names[:10]:
        m = [r["diag_summary"]["weight_max_mean"] for r in runs.get(("pacs", n), {}).values() if "diag_summary" in r]
        print(f"  {n:<24}{max(m) if m else float('nan'):.2f}")


def summary_b(base):
    runs = load("B", base)
    header("B", runs)
    shares = {}
    for d in DATA:
        T = DATASETS[d]["domains"]
        names = [n for x, n, _ in variants("B") if x == d]
        for label, metric in (("ordinary accuracy", ordinary), ("class-balanced accuracy", balanced)):
            acc = {n: per_seed(runs.get((d, n)), T, metric) for n in names}
            one = {n: {t: per_seed(runs.get((d, n)), [t], metric) for t in T} for n in names}
            print(f"\n=== {d}, {label}, half of the target domain, % ===\n{'':<24}" + "".join(f"{t[:10]:>12}" for t in T) + f"{'avg':>8}{'seeds':>7}")
            for n in names:
                print(f"{n:<24}" + "".join(f"{np.mean(list(one[n][t].values())) if one[n][t] else float('nan'):>12.2f}" for t in T)
                      + f"{np.mean(list(acc[n].values())) if acc[n] else float('nan'):>8.2f}{len(acc[n]):>7}")
            for lam in LAMBDAS:
                p, r, q = acc[f"perfect__lam{lam}"], acc[f"random__lam{lam}"], acc["direct"]
                ok = sorted(set(p) & set(r) & set(q))
                share = [(p[s] - r[s]) / (q[s] - r[s]) for s in ok]
                if metric is ordinary:
                    shares[d, lam] = share
                print(f"lambda {lam:<3} perfect - random {text(paired(p, r)):<24} direct - random {text(paired(q, r)):<24} "
                      f"SHARE RECOVERED {text(share)}{'  <-- MAIN' if metric is ordinary else '  (secondary)'}")
                print("           perfect - random by target: " + ", ".join(f"{t} {text(paired(one[f'perfect__lam{lam}'][t], one[f'random__lam{lam}'][t]))}" for t in T))
    if any(len(v) < 2 for v in shares.values()):
        print("\nVERDICT: incomplete")
        return
    over = [f"{d} lambda {lam}" for (d, lam), v in shares.items() if np.mean(v) > 1 / 3]
    print("\nVERDICT: " + (f"above one third for {', '.join(over)}: the claim must say 'at lambda 1', and stronger weighting recovers more" if over
                          else "all shares are below one third: the main claim also holds for stronger weighting"))
    unsure = [f"{d} lambda {lam}" for (d, lam), v in shares.items() if ci(v)[0] - ci(v)[1] < 1 / 3 < ci(v)[0] + ci(v)[1]]
    if unsure:
        print(f"The interval contains one third for {', '.join(unsure)}, so the data do not settle that side of the rule.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["run", "summary"])
    ap.add_argument("--job", choices=["A", "B"], required=True)
    ap.add_argument("--base", default="results/dec26")
    ap.add_argument("--features_dir", default="data")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--stop_at", type=float, default=float("inf"), help="unix time: start no run that would end after this")
    ap.add_argument("--steps", type=int, default=3000, help="only for smoke tests")
    ap.add_argument("--seeds", type=int, default=5, help="only for smoke tests")
    ap.add_argument("--device", default=None)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.what == "summary":
        return (summary_a if a.job == "A" else summary_b)(a.base)
    i, n = map(int, a.shard.split("/"))
    jobs = [j for j in build(a.job, a.base, a.features_dir) if j.seed < a.seeds][i::n]  # shards never depend on what is finished
    for j in jobs:
        j.steps, j.eval_every, j.device = a.steps, min(j.eval_every, a.steps), a.device or j.device
    todo = [j for j in jobs if not os.path.exists(os.path.join(run_dir(j), "result.json"))]
    print(f"job {a.job}: {len(jobs)} runs in this process, {len(todo)} still to do", flush=True)
    if a.dry:
        return
    keep_awake()
    longest = 0
    for k, j in enumerate(todo, 1):
        if time.time() + 1.5 * longest > a.stop_at:
            print(f"time limit: stopping before run {k} of {len(todo)}", flush=True)
            return
        print(f"[{k}/{len(todo)}] {os.path.basename(j.out_dir)}", end=" ", flush=True)
        t = time.time()
        train(j)
        longest = max(longest, time.time() - t)


if __name__ == "__main__":
    main()
