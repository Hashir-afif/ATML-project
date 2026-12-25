"""Corrected experiments. Every stage can be stopped and restarted: finished runs are skipped.

    python scripts/run_fixes.py tune        choose lambda on SOURCE validation (seeds 100, 101)
    python scripts/run_fixes.py oracle      analysis: how good must a pair signal be to help?
    python scripts/run_fixes.py core        corrected frozen comparison, 10 seeds
    python scripts/run_fixes.py corrupt     20% and 40% wrong-class partners
    python scripts/run_fixes.py original    old SupCon denominator with fixed sampling, 5 seeds
    python scripts/run_fixes.py lamsweep    does a perfect signal help once the pair loss is strong enough to matter?
    python scripts/run_fixes.py shortcut    do cross-domain pairs help when class and style are tied together?
    python scripts/run_fixes.py badpairs    40% wrong-class partners at lambda 1
    python scripts/run_fixes.py ft_oracle --shard 0/5     perfect signal vs noise with full fine-tuning
    python scripts/run_fixes.py dial        analysis at lambda 1: signal quality against accuracy, and a target-label control
    python scripts/run_fixes.py pair_content --shard 0/5   target oracle vs noise on correct and wrong-class pairs
    python scripts/run_fixes.py confirm --shard 0/5       fine-tuned ERM, TGP and TGP-shuffled on five NEW seeds
    python scripts/run_fixes.py finetune --shard 0/5      corrected fine-tuned comparison, 3 seeds
    python scripts/run_fixes.py <stage> --dry             count the runs only
    python scripts/run_fixes.py <stage> --summary         tables only
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from tgp.data import DOMAINS  # noqa: E402
from tgp.system import keep_awake  # noqa: E402
from tgp.train import get_args, run_dir, train  # noqa: E402

FIX = ["--fix_sampling", "--probe_holdout", "0.2", "--probe_size", "128"]
TGP = ["--floor", "0", "--clip", "3"]
NEG = ["--denominator", "neg"]
LAMBDAS = [0.03, 0.1, 0.25, 0.5]
PAIR_CONTENT_SHARDS = 5
PAIR_CONTENT_SEEDS = range(20, 30)
PAIR_CONTENT_CELLS = (
    ("perfect_correct", "1", "0"),
    ("noise_correct", "0", "0"),
    ("perfect_wrong", "1", "1"),
    ("noise_wrong", "0", "1"),
)
# name -> (method, extra flags, whose lambda it uses)
VARIANTS = {
    "erm": ("erm", [], None),
    "supcon": ("supcon", [], "supcon"),
    "supcon_hard": ("supcon_hard", [], "supcon_hard"),
    "pcl": ("pcl", [], "pcl"),
    "l2rw": ("l2rw", [], "l2rw"),
    "tgp": ("tgp", TGP, "tgp"),
    "tgp_shuffled": ("tgp_shuffled", TGP, "tgp"),
    "tgp_samedomain": ("tgp_samedomain", TGP, "tgp"),
    "tgp_gate": ("tgp", TGP + ["--gate"], "tgp_gate"),
    "tgp_gate_shuffled": ("tgp_shuffled", TGP + ["--gate"], "tgp_gate"),
}
TUNED = ["supcon", "supcon_hard", "pcl", "l2rw", "tgp", "tgp_gate"]
OLD_LAMBDA = {"supcon": 0.25, "supcon_hard": 0.5, "pcl": 0.25, "l2rw": 0.25, "tgp": 0.25}
FT_LAMBDA = {"supcon": 0.25, "supcon_hard": 0.1, "pcl": 0.1, "l2rw": 0.25, "tgp": 0.1, "tgp_gate": 0.1}


def job(out, name, target, seed, lam=None, extra=(), tag="", label=None):
    method, flags, _ = VARIANTS.get(name, (name, [], None))
    argv = ["--method", method, "--target", target, "--seed", str(seed), "--out_dir", os.path.join(out, (label or name) + tag)]
    return argv + FIX + flags + (["--lam", str(lam)] if lam is not None else []) + list(extra)


def chosen_lambdas(base):
    path = os.path.join(base, "lambdas.json")
    if not os.path.exists(path):
        sys.exit(f"{path} not found: run the 'tune' stage first")
    with open(path) as f:
        return json.load(f)


def build(stage, base):
    out = os.path.join(base, stage)
    if stage == "tune":
        return [job(out, v, t, s, lam, NEG, f"__lam{lam}")
                for v in TUNED for lam in LAMBDAS for t in DOMAINS for s in (100, 101)]
    if stage == "original":
        return [job(out, v, t, s, OLD_LAMBDA[VARIANTS[v][2]]) for v in
                ("supcon", "supcon_hard", "l2rw", "tgp", "tgp_shuffled", "tgp_samedomain")
                for t in DOMAINS for s in range(5)]
    if stage == "lamsweep":  # tested on half of the target, like the oracle stage
        split = NEG + ["--oracle_split"]
        oracle = {"noise": ["--oracle_mix", "0"], "perfect": ["--oracle_mix", "1"], "perfect_gate": ["--gate"]}
        return [j for lam in (1.0, 0.3, 3.0) for s in range(3) for t in DOMAINS for j in
                [job(out, "oracle", t, s, lam, split + TGP + x, f"__lam{lam}", n) for n, x in oracle.items()]
                + [job(out, v, t, s, lam, split, f"__lam{lam}") for v in ("supcon", "tgp", "tgp_gate")]]
    if stage == "shortcut":  # lambdas fixed in advance; all of them are reported
        jobs = []
        for keep in (1.0, 0.1, 0.3, 0.05):
            x, tag = NEG + ["--shortcut", str(keep)], f"__keep{keep}"
            jobs += [job(out, "erm", t, s, None, x, tag) for s in range(5) for t in DOMAINS]
            jobs += [job(out, "supcon", t, s, lam, x, tag, f"supcon-lam{lam}")
                     for lam in (0.25, 1.0, 3.0) for s in range(5) for t in DOMAINS]
        return jobs + [job(out, v, t, s, 1.0, NEG + ["--shortcut", str(keep)], f"__keep{keep}", f"{v}-lam1.0")
                       for keep in (0.1, 1.0) for s in range(3) for t in DOMAINS for v in ("tgp", "tgp_shuffled")]
    if stage == "badpairs":
        return [job(out, v, t, s, 1.0, NEG + ["--corrupt", q], f"__bad{q}") for s in range(3) for t in DOMAINS
                for q in ("0.4", "0.0") for v in ("supcon", "supcon_hard", "tgp", "tgp_shuffled", "tgp_gate")]
    if stage == "ft_oracle":
        ft = NEG + ["--oracle_split", "--backbone", "resnet18", "--steps", "5000", "--eval_every", "500",
                    "--diag_every", "50"]
        return [job(out, "oracle", t, s, 1.0, ft + TGP + ["--oracle_mix", m], "__lam1.0", n)
                for s in range(3) for t in DOMAINS for n, m in (("perfect", "1"), ("noise", "0"))]
    if stage == "dial":  # frozen, tested on half of the target; needs the original data/pacs_resnet18_feats.pt
        x = NEG + ["--oracle_split", "--log_oracle_rho"]
        dial = [("noise", "0"), ("mix0.1", "0.1"), ("mix0.2", "0.2"), ("mix0.4", "0.4"), ("mix0.7", "0.7"), ("perfect", "1")]
        return [j for s in range(5) for t in DOMAINS for j in
                [job(out, "erm", t, s, None, x)] + [job(out, v, t, s, 1.0, x) for v in ("supcon", "tgp", "tgp_shuffled", "erm_target")]
                + [job(out, "oracle", t, s, 1.0, x + TGP + ["--oracle_mix", m], label=n) for n, m in dial]]
    if stage == "pair_content":
        flags = NEG + TGP + ["--oracle_split", "--audit_pair_content"]
        # Interleave five seeds so shard i owns seeds 20+i and 25+i, with all four cells and targets.
        return [job(out, "oracle", t, s, 1.0, flags + ["--oracle_mix", mix, "--corrupt", corrupt], label=name)
                for seeds in (PAIR_CONTENT_SEEDS[:PAIR_CONTENT_SHARDS], PAIR_CONTENT_SEEDS[PAIR_CONTENT_SHARDS:])
                for t in DOMAINS for name, mix, corrupt in PAIR_CONTENT_CELLS for s in seeds]
    if stage == "confirm":  # the finetune stage on new seeds; seeds 0-2 suggested the question, so they do not count here
        ft = NEG + ["--backbone", "resnet18", "--steps", "5000", "--eval_every", "500", "--diag_every", "50", "--ema_decay", "0.999"]
        return [job(out, v, t, s, FT_LAMBDA.get(VARIANTS[v][2]), ft) for s in range(3, 8) for t in DOMAINS
                for v in ("erm", "tgp", "tgp_shuffled")]
    if stage == "finetune":
        # matches scripts/finetune_sweep.py (the original 3-seed table): 5000 steps, eval every 500, diag every 50,
        # default lrs / weight decay. Added: EMA of the weights (decay fixed in advance, not tuned) and the final model.
        ft = NEG + ["--backbone", "resnet18", "--steps", "5000", "--eval_every", "500", "--diag_every", "50",
                    "--ema_decay", "0.999", "--save_model"]
        core = [job(out, v, t, s, FT_LAMBDA.get(VARIANTS[v][2]), ft) for s in range(3) for t in DOMAINS
                for v in ("erm", "supcon", "supcon_hard", "l2rw", "tgp", "tgp_shuffled")]
        # Gated TGP fixes problems 5-6 (unbounded weights, uniform fallback); its shuffled version separates
        # "better pairs" from "less alignment". Appended AFTER the 72 core runs: core runs keep their shard
        # (index k -> shard k % n) and each shard runs them first, so the core comparison finishes even if time runs out.
        gated = [job(out, v, t, s, FT_LAMBDA[VARIANTS[v][2]], ft) for s in range(3) for t in DOMAINS
                 for v in ("tgp_gate", "tgp_gate_shuffled")]
        return core + gated
    lam = chosen_lambdas(base)
    if stage == "core":
        return [job(out, v, t, s, lam.get(VARIANTS[v][2]), NEG) for s in range(10) for v in VARIANTS for t in DOMAINS]
    if stage == "corrupt":
        return [job(out, v, t, s, lam[VARIANTS[v][2]], NEG + ["--corrupt", str(q)], f"__bad{q}")
                for q in (0.4, 0.2) for s in range(5) for t in DOMAINS
                for v in ("supcon", "supcon_hard", "l2rw", "tgp", "tgp_shuffled", "tgp_gate")]
    if stage == "oracle":
        split = NEG + ["--oracle_split"]
        jobs = [job(out, v, t, s, lam.get(VARIANTS[v][2]), split) for s in range(5) for t in DOMAINS
                for v in ("erm", "supcon", "tgp")]
        return jobs + [job(out, "oracle", t, s, lam["tgp"], split + TGP + ["--oracle_mix", str(m)], f"__mix{m}")
                       for s in range(5) for t in DOMAINS for m in (1.0, 0.0, 0.5, 0.25)] + [
            job(out, "oracle", t, s, lam["tgp_gate"], split + TGP + ["--gate"], "__gate") for s in range(5) for t in DOMAINS]
    raise ValueError(stage)


def load(out):
    runs = defaultdict(dict)
    for p in glob.glob(os.path.join(out, "*", "*", "*", "seed*", "result.json")):
        with open(p) as f:
            r = json.load(f)
        name = os.path.relpath(p, out).split(os.sep)[0]
        runs[name][(r["config"]["target"], r["config"]["seed"])] = r
    return runs


def write_lambdas(base):
    runs, best = load(os.path.join(base, "tune")), {}
    print(f"{'variant':<14}" + "".join(f"lam={lam:<8}" for lam in LAMBDAS) + "chosen   (mean source-val accuracy)")
    for v in TUNED:
        val = [100 * np.mean([r["best_val"] for r in runs[f"{v}__lam{lam}"].values()]) for lam in LAMBDAS]
        best[v] = LAMBDAS[int(np.argmax(val))]
        print(f"{v:<14}" + "".join(f"{x:<12.2f}" for x in val) + str(best[v]))
    with open(os.path.join(base, "lambdas.json"), "w") as f:
        json.dump(best, f, indent=1)


def reference(stage, name):
    """The row each variant is compared with: always at the same lambda / corruption / shortcut level."""
    tag = name.split("__")[-1]
    if stage in ("lamsweep", "ft_oracle"):
        return "noise__" + tag
    if stage == "dial":
        return "noise"
    if stage == "pair_content":
        return "noise_" + name.split("_", 1)[1]
    if stage == "shortcut":
        return "erm__" + tag
    if stage in ("corrupt", "badpairs"):
        return "tgp__" + tag
    return "tgp"


def summary(stage, base):
    runs = load(os.path.join(base, stage))
    if stage == "lamsweep":  # add the lambda 0.03 runs of the oracle stage (same test images), seeds 0-2 only
        old = load(os.path.join(base, "oracle"))
        for new, name in (("erm", "erm"), ("supcon__lam0.03", "supcon"), ("tgp__lam0.03", "tgp"),
                          ("perfect__lam0.03", "oracle__mix1.0"), ("noise__lam0.03", "oracle__mix0.0"),
                          ("perfect_gate__lam0.03", "oracle__gate")):
            lams = {r["config"]["lam"] for r in old.get(name, {}).values()}
            if name == "erm" or lams == {0.03}:
                runs[new] = {k: r for k, r in old.get(name, {}).items() if k[1] < 3}
    acc = {n: {k: 100 * r["test_at_best_val"] for k, r in rs.items()} for n, rs in runs.items()}
    # complete seeds only, averaged over the four folds: folds of one seed are not independent samples
    seeds = {n: {s: np.mean([a[(t, s)] for t in DOMAINS]) for s in {k[1] for k in a}
                 if all((t, s) in a for t in DOMAINS)} for n, a in acc.items()}
    ref = {"lamsweep": "noise at the same lambda", "ft_oracle": "noise", "dial": "noise",
           "pair_content": "noise at the same corruption level", "shortcut": "erm at the same keep level",
           "corrupt": "tgp at the same corruption", "badpairs": "tgp at the same corruption"}.get(stage, "tgp")
    print(f"\n{stage}: target accuracy at the best source-val checkpoint. diff = row minus "
          f"{ref}, 95% t-interval over "
          f"seeds\n{'variant':<24}" + "".join(f"{t[:7]:>9}" for t in DOMAINS) + f"{'avg':>8}{'worst':>8}{'std':>7}"
          f"{'seeds':>7}   diff")
    grouped = stage in ("lamsweep", "shortcut", "corrupt", "badpairs")
    for n in sorted(seeds, key=lambda n: (n.split("__")[-1] if grouped else "", -np.mean(list(seeds[n].values()) or [0]))):
        v = seeds[n]
        if not v:
            print(f"{n:<24}  no complete seed yet")
            continue
        r = reference(stage, n)
        fold = [np.mean([acc[n][(t, s)] for s in v]) for t in DOMAINS]
        text, both = "", sorted(set(v) & set(seeds.get(r, {})))
        if n != r and len(both) > 1:
            d = np.array([v[s] - seeds[r][s] for s in both])
            half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
            text = f"{d.mean():+.2f} [{d.mean() - half:+.2f}, {d.mean() + half:+.2f}]"
        std = np.std(list(v.values()), ddof=1) if len(v) > 1 else float("nan")
        print(f"{n:<24}" + "".join(f"{x:>9.2f}" for x in fold)
              + f"{np.mean(fold):>8.2f}{min(fold):>8.2f}{std:>7.2f}{len(v):>7}   {text}")
    if stage == "pair_content":
        expected = set(PAIR_CONTENT_SEEDS)
        if any(set(seeds.get(name, {})) != expected for name, _, _ in PAIR_CONTENT_CELLS):
            print("\nThe planned comparison requires complete results for all four cells and ten seeds.")
            return
        correct = np.array([seeds["perfect_correct"][s] - seeds["noise_correct"][s] for s in PAIR_CONTENT_SEEDS])
        wrong = np.array([seeds["perfect_wrong"][s] - seeds["noise_wrong"][s] for s in PAIR_CONTENT_SEEDS])
        print("\nPre-specified comparisons, paired by seed, 95% t-interval (percentage points)")
        for name, d in (("oracle gain on correct pairs", correct), ("oracle gain on wrong pairs", wrong),
                        ("interaction (correct gain minus wrong gain)", correct - wrong)):
            mean = d.mean()
            half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
            print(f"  {name}: {mean:+.2f} [{mean - half:+.2f}, {mean + half:+.2f}], {len(d)} seeds")
    if stage in ("dial", "confirm"):
        print("\npre-specified comparisons, paired by seed, 95% t-interval")
        for a, b in {"dial": [("perfect", "erm_target"), ("erm_target", "erm"), ("perfect", "noise"), ("tgp", "tgp_shuffled"), ("tgp", "noise")],
                     "confirm": [("tgp", "erm"), ("tgp", "tgp_shuffled")]}[stage]:
            both = sorted(set(seeds.get(a, {})) & set(seeds.get(b, {})))
            if len(both) > 1:
                d = np.array([seeds[a][s] - seeds[b][s] for s in both])
                half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
                print(f"  {a} - {b}: {d.mean():+.2f} [{d.mean() - half:+.2f}, {d.mean() + half:+.2f}], {len(d)} seeds")
    if stage == "dial":
        print("\nagreement of the scores with the true target utility (Spearman, mean over training) and accuracy")
        for n in ("noise", "mix0.1", "mix0.2", "mix0.4", "mix0.7", "perfect", "tgp", "tgp_shuffled"):
            rho = [r.get("score_vs_oracle_rho", 1.0 if n == "perfect" else np.nan) for r in runs.get(n, {}).values()]
            if rho and seeds.get(n):
                print(f"  {n:<14} rho {np.nanmean(rho):+.2f}   accuracy {np.mean(list(seeds[n].values())):.2f}")
        print("  (tgp_shuffled: rho of the scores before they are shuffled)")
    if stage == "oracle":
        print("\nsignal quality actually achieved (Spearman with the true target utility)")
        for n in sorted(n for n in runs if n.startswith("oracle__")):
            print(f"  {n}: {np.mean([r.get("score_vs_oracle_rho", 1.0) for r in runs[n].values()]):.2f}")
    if stage in ("corrupt", "badpairs"):
        print("\ncatching wrong-class partners (AUROC, 0.5 = chance) and their weight relative to the average pair")
        for n in sorted(runs):
            d = [r["diag_summary"] for r in runs[n].values() if "diag_summary" in r]
            if d and d[0]["auroc_bad_low_utility"] is not None:
                print(f"  {n:<24} low utility {np.mean([x['auroc_bad_low_utility'] for x in d]):.2f}   high distance "
                      f"{np.mean([x['auroc_bad_high_distance'] for x in d]):.2f}   weight "
                      f"{np.mean([x['weight_on_bad_pairs'] for x in d]):.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["tune", "oracle", "core", "corrupt", "original", "finetune", "lamsweep", "shortcut",
                                      "badpairs", "ft_oracle", "dial", "pair_content", "confirm"])
    ap.add_argument("--base", default="results/fixes")
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th job, starting from i")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="extra flags for tgp.train (put last)")
    args = ap.parse_args()
    if not args.summary:
        i, n = map(int, args.shard.split("/"))
        jobs = [get_args(j + args.extra) for j in build(args.stage, args.base)[i::n]]
        todo = [a for a in jobs if not os.path.exists(os.path.join(run_dir(a), "result.json"))]
        print(f"{args.stage}: {len(jobs)} runs in this shard, {len(todo)} still to do", flush=True)
        if args.dry:
            return
        keep_awake()
        for k, a in enumerate(todo, 1):
            if os.path.exists(os.path.join(ROOT, "PAUSE")):  # created by pause_fixes.bat; finished runs are kept
                print(f"\nPAUSE file found: stopping cleanly before run {k}/{len(todo)}", flush=True)
                sys.exit(3)
            print(f"[{k}/{len(todo)}] {os.path.basename(a.out_dir)}", end=" ", flush=True)
            train(a)
    if args.stage == "tune":
        write_lambdas(args.base)
    else:
        summary(args.stage, args.base)


if __name__ == "__main__":
    main()
