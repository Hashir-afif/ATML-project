"""Office-Home with frozen features: does the PACS finding hold on a second dataset? (see OFFICE_HOME.md)

    python scripts/run_officehome.py run --shard 0/4 [--part erm]     finished runs are skipped
    python scripts/run_officehome.py check                            safety check: balanced against ordinary ERM
    python scripts/run_officehome.py summary                          all tables
    python scripts/run_officehome.py run --part followup --out results/officehome_followup      the follow-up, 120 runs
    python scripts/run_officehome.py followup --out results/officehome_followup                 its table
    python scripts/run_officehome.py run --dry                        count the runs only

280 runs, fixed in advance: 5 seeds x 4 targets x (erm, erm_random, and 6 methods at lambda 0.3 and 1.0).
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
from tgp.train import get_args, run_dir, train  # noqa: E402

DOMAINS = DATASETS["officehome"]["domains"]
SEEDS, LAMBDAS = range(5), ("0.3", "1.0")
# every run: corrected flags, 20% of source training images only for judges, half the target only for analysis, tested on the other half
BASE = ["--dataset", "officehome", "--fix_sampling", "--probe_holdout", "0.2", "--probe_size", "128", "--denominator", "neg", "--oracle_split"]
BALANCED = ["--classes_per_batch", "8"]  # 8 classes x 4 images per source domain = 128 cross-domain positive pairs
TGP = ["--floor", "0", "--clip", "3"]
METHODS = {
    "supcon": ["--method", "supcon"],
    "tgp": ["--method", "tgp", *TGP, "--log_oracle_rho"],
    "tgp_shuffled": ["--method", "tgp_shuffled", *TGP, "--log_oracle_rho"],
    "perfect": ["--method", "oracle", *TGP, "--oracle_mix", "1"],
    "noise": ["--method", "oracle", *TGP, "--oracle_mix", "0"],
    "erm_target": ["--method", "erm_target"],
}
# (a, b): reported as a - b. The first two are the main comparisons.
COMPARE = [("perfect", "noise"), ("tgp", "tgp_shuffled"), ("tgp", "noise"), ("perfect", "erm_target"), ("erm_target", "erm"), ("supcon", "erm"),
           ("tgp", "erm"), ("supcon", "erm_random"), ("tgp", "erm_random")]  # a win over plain training counts only against erm_random


def build(out, part="all"):
    def job(name, target, seed, flags):
        return [*flags, *BASE, "--target", target, "--seed", str(seed), "--out_dir", os.path.join(out, name)]
    erm = [j for s in SEEDS for t in DOMAINS for j in
           (job("erm", t, s, ["--method", "erm", *BALANCED]), job("erm_random", t, s, ["--method", "erm"]))]
    pairs = [job(f"{m}__lam{lam}", t, s, [*f, "--lam", lam, *BALANCED]) for s in SEEDS for t in DOMAINS for lam in LAMBDAS for m, f in METHODS.items()]
    # Follow-up, planned after the 280 runs: a judge with the whole labelled target half, as on PACS. noise is repeated as a check.
    follow = [job(f"{n}__lam{lam}", t, s, [*f, "--lam", lam, *BALANCED]) for s in SEEDS for t in DOMAINS for lam in LAMBDAS for n, f in
              (("perfect_full", [*METHODS["perfect"], "--oracle_full"]), ("noise", METHODS["noise"]),
               ("erm_target_full", [*METHODS["erm_target"], "--oracle_full"]))]
    return {"all": erm + pairs, "erm": erm, "pairs": pairs, "followup": follow}[part]


def load(out):
    """{name: {(target, seed): result}}"""
    runs = {}
    for p in glob.glob(os.path.join(out, "*", "*", "*", "seed*", "result.json")):
        with open(p) as f:
            r = json.load(f)
        runs.setdefault(os.path.relpath(p, out).split(os.sep)[0], {})[(r["config"]["target"], r["config"]["seed"])] = r
    return runs


def per_seed(rs, key):
    """Complete seeds only, averaged over the four targets: targets of one seed are not independent samples."""
    return {s: 100 * np.mean([rs[(t, s)][key] for t in DOMAINS]) for s in SEEDS if all((t, s) in rs for t in DOMAINS)}


def diff(a, b):
    both = sorted(set(a) & set(b))
    d = np.array([a[s] - b[s] for s in both])
    if len(d) < 2:
        return "not enough complete seeds"
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
    return f"{d.mean():+.2f} [{d.mean() - half:+.2f}, {d.mean() + half:+.2f}], {len(d)} seeds"


def check(out):
    """Stop if class-balanced ERM is over 2 points worse than ordinary ERM. Decided on SOURCE validation, never on the target."""
    runs = load(out)
    gap = {}
    for key, what in (("best_val", "source validation"), ("test_at_best_val", "target (reported only)")):
        a, b = (per_seed(runs.get(n, {}), key) for n in ("erm", "erm_random"))
        if len(a) < len(SEEDS) or len(b) < len(SEEDS):
            sys.exit("check: the 40 ERM runs are not complete")
        gap[key] = np.mean(list(a.values())) - np.mean(list(b.values()))
        print(f"balanced ERM {np.mean(list(a.values())):.2f}, ordinary ERM {np.mean(list(b.values())):.2f}, difference {gap[key]:+.2f}   {what}")
    if gap["best_val"] < -2:
        print("STOP: class-balanced batches cost ERM more than 2 points. Tell Hashir before running anything else.")
        sys.exit(4)
    print("check passed")


def summary(out):
    runs = load(out)
    print(f"Office-Home, frozen ResNet-18: target accuracy at the best source-val checkpoint, {sum(map(len, runs.values()))}/280 runs\n")
    acc = {n: per_seed(rs, "test_at_best_val") for n, rs in runs.items()}
    print(f"{'variant':<24}" + "".join(f"{t[:10]:>12}" for t in DOMAINS) + f"{'avg':>8}{'std':>7}{'seeds':>7}{'rho':>8}")
    for n in ["erm", "erm_random"] + [f"{m}__lam{lam}" for lam in LAMBDAS for m in METHODS]:
        v = acc.get(n)
        if not v:
            print(f"{n:<24}  no complete seed yet")
            continue
        fold = [100 * np.mean([runs[n][(t, s)]["test_at_best_val"] for s in v]) for t in DOMAINS]
        rho = [r["score_vs_oracle_rho"] for r in runs[n].values() if "score_vs_oracle_rho" in r] if n.startswith("tgp") else []
        print(f"{n:<24}" + "".join(f"{x:>12.2f}" for x in fold) + f"{np.mean(fold):>8.2f}"
              + f"{np.std(list(v.values()), ddof=1) if len(v) > 1 else float('nan'):>7.2f}{len(v):>7}" + (f"{np.mean(rho):>+8.2f}" if rho else ""))
    print("rho: agreement of TGP's scores with the true target utility (for tgp_shuffled: before shuffling)")
    for lam in LAMBDAS:
        print(f"\nlambda {lam}, differences paired by seed, 95% t-interval (the first two are the main comparisons)")
        for a, b in COMPARE:
            x, y = (acc.get(n if n in ("erm", "erm_random") else f"{n}__lam{lam}", {}) for n in (a, b))
            print(f"  {a + ' - ' + b:<24} {diff(x, y)}")
    print(f"\nsampler check: erm - erm_random  {diff(acc.get('erm', {}), acc.get('erm_random', {}))}")


def followup(out, first):
    """perfect_full against noise (same session), and against the 128-image judge of the main experiment if its results are here."""
    new, old = load(out), load(first)
    for n in sorted(new):
        v = per_seed(new[n], "test_at_best_val")
        fold = [100 * np.mean([r["test_at_best_val"] for (t, _), r in new[n].items() if t == d]) for d in DOMAINS]
        print(f"{n:<26}" + "".join(f"{x:>9.2f}" for x in fold) + f"{np.mean(list(v.values()) or [np.nan]):>9.2f}   {len(v)} seeds")
    acc, acc0 = ({n: per_seed(rs, "test_at_best_val") for n, rs in r.items()} for r in (new, old))
    for lam in LAMBDAS:
        print(f"\nlambda {lam}")
        for a, b, y in (("perfect_full", "noise", acc), ("perfect_full", "erm_target_full", acc), ("perfect_full", "perfect", acc0)):
            print(f"  {a + ' - ' + b:<32} {diff(acc.get(f'{a}__lam{lam}', {}), y.get(f'{b}__lam{lam}', {}))}")
        k = f"noise__lam{lam}"
        if k in old and k in new:
            print(f"  noise identical to the main experiment: {sum(r['history'] == old[k][i]['history'] for i, r in new[k].items() if i in old[k])} of {len(new[k])} runs")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["run", "check", "summary", "followup"])
    ap.add_argument("--out", default="results/officehome_frozen")
    ap.add_argument("--part", choices=["all", "erm", "pairs", "followup"], default="all")
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th job, starting from i")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="extra flags for tgp.train (put last)")
    a = ap.parse_args()
    if a.what == "followup":
        return followup(a.out, "results/officehome_frozen")
    if a.what != "run":
        return (check if a.what == "check" else summary)(a.out)
    i, n = map(int, a.shard.split("/"))
    jobs = [get_args(j + a.extra) for j in build(a.out, a.part)[i::n]]
    todo = [j for j in jobs if not os.path.exists(os.path.join(run_dir(j), "result.json"))]
    print(f"officehome {a.part}: {len(jobs)} runs in this shard, {len(todo)} still to do", flush=True)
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
