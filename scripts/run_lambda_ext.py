"""Lambda 30 and 100 on PACS. Added because the share was still rising at lambda 10. Plan: LAMBDA_EXT.md

    python scripts/run_lambda_ext.py run --features_dir <data> [--shard 0/2]
    python scripts/run_lambda_ext.py summary --job_b <results/dec26 of Job B>
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_dec26 as R  # noqa: E402

BASE, LAMS = "results/lambda_ext", ("30", "100")


def variants(_job):
    return [("pacs", f"{w}__lam{lam}", [*f, "--weight_on", "examples", "--lam", lam]) for lam in LAMS for w, f in (("perfect", R.PERFECT), ("random", R.RANDOM))] + [
        ("pacs", f"direct__lam{lam}", ["--method", "erm_target", "--lam", lam]) for lam in LAMS]


def summary(job_b):
    T, new, old = R.DATASETS["pacs"]["domains"], R.load("L", BASE), R.load("B", job_b)
    print(f"{sum(map(len, new.values()))} of 120 runs. GPU: {sorted({r['gpu'] for v in (*new.values(), *old.values()) for r in v.values()})}")
    acc, tab = {}, {}
    for (d, n), rs in (*old.items(), *new.items()):
        if d == "pacs":
            acc[n], tab[n] = R.per_seed(rs, T, R.ordinary), [np.mean([R.ordinary(rs[t, s]) for s in R.SEEDS]) for t in T]
    print(f"{'':<18}" + "".join(f"{t[:10]:>12}" for t in T) + f"{'avg':>8}")
    for n in sorted(acc, key=lambda n: (n.split("__")[0], int(n.split("lam")[1]) if "lam" in n else 1)):
        print(f"{n:<18}" + "".join(f"{x:>12.2f}" for x in tab[n]) + f"{np.mean(list(acc[n].values())):>8.2f}")
    main, series = {}, {}
    for lam in ("3", "10", *LAMS):
        p, r, d1 = acc[f"perfect__lam{lam}"], acc[f"random__lam{lam}"], acc["direct"]
        series[lam] = [(p[s] - r[s]) / (d1[s] - r[s]) for s in R.SEEDS]
        line = f"lambda {lam:<4} perfect - random {R.text(R.paired(p, r))}"
        if lam in LAMS:
            d = acc[f"direct__lam{lam}"]
            main[lam] = [(p[s] - r[s]) / (d[s] - r[s]) for s in R.SEEDS]
            line += f"   direct - random {R.text(R.paired(d, r))}   SHARE, direct at the same lambda {R.text(main[lam])}  <-- MAIN"
        print(line + f"   share, direct at lambda 1 {R.text(series[lam])}")
    for a, b in (("30", "10"), ("100", "10"), ("100", "30")):
        print(f"share (direct at lambda 1), lambda {a} - lambda {b}: {R.text([x - y for x, y in zip(series[a], series[b])])}")
    over = any(np.mean(v) > 1 / 3 for v in (*main.values(), *series.values()))
    m = {k: np.mean(v) for k, v in series.items()}
    print("VERDICT:", "a share is above one third: remove 'less than a third' everywhere" if over else "every share is below one third")
    print("VERDICT:", "still rising at lambda 100: the maximum is unknown" if m["100"] > max(m["30"], m["10"], m["3"]) else f"no longer rising; highest share seen {max(m.values()):.2f} at lambda {max(m, key=m.get)}")


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        ap = argparse.ArgumentParser()
        ap.add_argument("what")
        ap.add_argument("--job_b", required=True)
        summary(ap.parse_args().job_b)
    else:
        R.variants = variants
        sys.argv += ["--job", "B", "--base", BASE]
        build = R.build
        R.build = lambda job, base, features_dir="data": build("L", base, features_dir)
        R.main()
