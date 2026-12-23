"""Final 3-seed comparison for the report (fine-tuned ResNet-18, or any results folder).

Accuracy is target accuracy at the best source-val checkpoint. For each method: per-domain mean over
seeds, the 4-domain average (mean ± std over seeds), worst domain, and step time. Then paired
comparisons of TGP against every other method over the (domain, seed) pairs, with a Wilcoxon
signed-rank test. Refuses to report averages if any run is missing (partial averages are misleading).

    python scripts/final_table.py                                  # -> docs/results/finetune_final_summary.md
    python scripts/final_table.py --results results/final --out docs/results/frozen_final_table.md
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
SHORT = {"art_painting": "Art", "cartoon": "Cartoon", "photo": "Photo", "sketch": "Sketch",
         "art": "Art", "clipart": "Clipart", "product": "Product", "real_world": "Real World"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/finetune_resnet18")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--ref", default="tgp", help="method compared pairwise against all others")
    ap.add_argument("--out", default="docs/results/finetune_final_summary.md")
    args = ap.parse_args()

    acc, ms = {}, {}
    for p in glob.glob(f"{args.results}/*/*/seed*/result.json"):
        r = json.load(open(p)); c = r["config"]
        if c["seed"] in args.seeds:
            acc[(c["method"], c["target"], c["seed"])] = 100 * r["test_at_best_val"]
            ms.setdefault(c["method"], []).append(r["ms_per_step"])
    methods = sorted({k[0] for k in acc})
    DOMAINS = sorted({k[1] for k in acc})
    missing = [(m, t, s) for m in methods for t in DOMAINS for s in args.seeds if (m, t, s) not in acc]
    if missing:
        sys.exit(f"{len(missing)} runs missing, not reporting averages:\n  " + "\n  ".join(map(str, missing)))

    rows = []
    for m in methods:
        per_seed = [np.mean([acc[(m, t, s)] for t in DOMAINS]) for s in args.seeds]
        rows.append((m, [np.mean([acc[(m, t, s)] for s in args.seeds]) for t in DOMAINS],
                     np.mean(per_seed), np.std(per_seed, ddof=1),
                     np.mean([min(acc[(m, t, s)] for t in DOMAINS) for s in args.seeds]), np.mean(ms[m])))
    rows.sort(key=lambda r: -r[2])

    n = len(args.seeds)
    out = [f"# Final comparison: `{args.results}` ({n} seeds x 4 held-out domains, {len(acc)} runs)", "",
           "Target accuracy (%) at the best source-validation checkpoint. Avg = mean over seeds of the "
           "4-domain average (± std over seeds). Worst = mean over seeds of the worst domain.", "",
           "| Method | " + " | ".join(SHORT[t] for t in DOMAINS) + " | **Avg** | Worst | ms/step |",
           "|---|" + "---|" * (len(DOMAINS) + 3)]
    for m, dom, avg, sd, worst, t in rows:
        name = f"**{m}**" if m == args.ref else m
        out.append(f"| {name} | " + " | ".join(f"{v:.2f}" for v in dom) + f" | **{avg:.2f}** ± {sd:.2f} | {worst:.2f} | {t:.0f} |")

    out += ["", f"## Paired: {args.ref} minus each method (same domain and seed, {4 * n} pairs)", "",
            "| vs | Mean diff | Wins / ties / losses | Wilcoxon p |", "|---|---|---|---|"]
    for m in [r[0] for r in rows if r[0] != args.ref]:
        d = np.array([acc[(args.ref, t, s)] - acc[(m, t, s)] for t in DOMAINS for s in args.seeds])
        p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        out.append(f"| {m} | {d.mean():+.2f} | {(d > 0).sum()} / {(d == 0).sum()} / {(d < 0).sum()} | {p:.3f} |")
    text = "\n".join(out) + "\n"
    print(text)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
