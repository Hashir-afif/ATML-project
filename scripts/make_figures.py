"""Figures for the report and supervisor summary -> docs/figures/*.png. Re-runnable as results grow.

    python scripts/make_figures.py
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import rankdata, spearmanr  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
OUT = "docs/figures"
os.makedirs(OUT, exist_ok=True)

# Reference palette (dataviz skill, light mode): validated categorical order + neutrals.
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#a3a29c", "#e6e5e1", "#fcfcfb"
NEUTRAL = "#b9b8b2"
DOMAINS = ["art_painting", "cartoon", "photo", "sketch"]
SHORT = {"art_painting": "Art", "cartoon": "Cartoon", "photo": "Photo", "sketch": "Sketch"}
NAMES = {"erm": "ERM", "supcon": "SupCon (uniform)", "supcon_hard": "SupCon (hardness-weighted)",
         "pcl": "PCL", "l2rw": "L2RW (pair-level)", "tgp": "TGP (ours)",
         "tgp_shuffled": "TGP, shuffled weights", "tgp_samedomain": "TGP, same-domain probe"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
})


def save(fig, name):
    fig.savefig(f"{OUT}/{name}", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("wrote", f"{OUT}/{name}")


def load_runs(root):
    acc = {}
    for p in glob.glob(f"{root}/*/*/seed*/result.json"):
        c = json.load(open(p))
        acc[(c["config"]["method"], c["config"]["target"], c["config"]["seed"])] = 100 * c["test_at_best_val"]
    return acc


def complete_seeds(acc):
    methods = {k[0] for k in acc}
    seeds = sorted({k[2] for k in acc})
    return [s for s in seeds if all((m, t, s) in acc for m in methods for t in DOMAINS)]


def method_bars(root, title, name):
    acc = load_runs(root)
    seeds = complete_seeds(acc)
    methods = sorted({k[0] for k in acc})
    stats = []
    for m in methods:
        per_seed = [np.mean([acc[(m, t, s)] for t in DOMAINS]) for s in seeds]
        stats.append((m, np.mean(per_seed), np.std(per_seed, ddof=1) if len(seeds) > 1 else 0.0))
    stats.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    y = np.arange(len(stats))
    colors = [BLUE if m == "tgp" else (NEUTRAL if m.startswith("tgp_") else INK2) for m, _, _ in stats]
    if len(seeds) > 1:
        ax.errorbar([s[1] for s in stats], y, xerr=[s[2] for s in stats], fmt="none", ecolor=MUTED,
                    elinewidth=1.5, capsize=3, zorder=2)
    ax.scatter([s[1] for s in stats], y, s=[90 if m == "tgp" else 60 for m, _, _ in stats], c=colors,
               edgecolors=SURFACE, linewidths=2, zorder=3)
    for yi, (m, mean, sd) in zip(y, stats):
        ax.text(mean + max(sd, 0) + 0.08, yi, f"{mean:.2f}", va="center", fontsize=9,
                color=INK if m == "tgp" else INK2, fontweight="bold" if m == "tgp" else "normal")
    ax.set_yticks(y, [NAMES[s[0]] for s in stats])
    lo = min(s[1] - s[2] for s in stats)
    hi = max(s[1] + s[2] for s in stats)
    ax.set_xlim(lo - 0.3, hi + 0.5)
    ax.set_ylim(-0.6, len(stats) - 0.4)
    seed_txt = f"{len(seeds)} seeds, mean ± std" if len(seeds) > 1 else f"seed {seeds[0]} only"
    ax.set_xlabel(f"Average target accuracy over 4 held-out domains (%), {seed_txt}")
    ax.set_title(title, loc="left")
    save(fig, name)
    return seeds


def probe_noise():
    sizes = [32, 128, 512]
    data = {"Sketch held out": [0.591, 0.772, 0.891], "Cartoon held out": [0.589, 0.746, 0.854]}
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    for (lab, v), col in zip(data.items(), [BLUE, ORANGE]):
        ax.plot(sizes, v, color=col, lw=2, marker="o", ms=7, markeredgecolor=SURFACE, markeredgewidth=2)
        ax.text(sizes[-1] * 1.12, v[-1], lab, color=INK2, va="center", fontsize=9)
    ax.axhline(0.5, color=MUTED, lw=1, ls="--")
    ax.text(34, 0.515, "coin flip", color=INK2, fontsize=8.5)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes, [str(s) for s in sizes])
    ax.set_xlim(26, 1100)
    ax.set_ylim(0.45, 0.95)
    ax.set_xlabel("Probe batch size (images)")
    ax.set_ylabel("Sign agreement of two\nindependent utility estimates")
    ax.set_title("A 32-image probe gives near-random utility signs", loc="left")
    save(fig, "fig2_probe_noise.png")


def oracle_figures():
    df = pd.read_csv("results/oracle/oracle_rows.csv")
    sig = [("rho_samedomain", "Same-domain probe"), ("rho_tgp_fullC", "TGP probe (all of domain C)"),
           ("rho_cos_fullC", "TGP probe, cosine form"), ("rho_mixed_src", "Mixed all-source probe (L2RW)"),
           ("rho_tgp_p128", "TGP probe, 128 images (as trained)"),
           ("rho_hardness", "Feature distance (hardness)"), ("rho_random", "Random")]
    per_seed = df.groupby("seed")[[s for s, _ in sig]].mean()
    mean, sd = per_seed.mean(), per_seed.std()

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    y = np.arange(len(sig))[::-1]
    cols = [BLUE if ("tgp" in s or "cos" in s) else (ORANGE if s == "rho_hardness" else (MUTED if s == "rho_random" else NEUTRAL))
            for s, _ in sig]
    ax.barh(y, [mean[s] for s, _ in sig], height=0.62, color=cols, edgecolor=SURFACE, linewidth=2)
    ax.errorbar([mean[s] for s, _ in sig], y, xerr=[sd[s] for s, _ in sig], fmt="none", ecolor=INK2,
                elinewidth=1, capsize=2.5)
    for yi, (s, _) in zip(y, sig):
        ax.text(max(mean[s], 0) + sd[s] + 0.008, yi, f"{mean[s]:.2f}", va="center", fontsize=9, color=INK2)
    ax.set_yticks(y, [lab for _, lab in sig])
    ax.axvline(0, color=INK2, lw=1)
    ax.set_xlim(-0.03, 0.34)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Rank correlation with the pair's utility on the held-out target (mean ± std over seeds)")
    ax.set_title("Gradient utility predicts target usefulness; feature distance does not", loc="left")
    save(fig, "fig3_oracle_signals.png")

    steps = sorted(df["step"].unique())
    by_step = df.groupby("step")
    fig, ax = plt.subplots(figsize=(6.0, 3.5))
    lines = [("rho_samedomain", "Same-domain probe", ORANGE, "-"),
             ("rho_tgp_fullC", "TGP probe", BLUE, "-"),
             ("rho_mixed_src", "Mixed probe (L2RW)", AQUA, "-"),
             ("rho_hardness", "Hardness", INK2, "--"), ("rho_random", "Random", MUTED, ":")]
    for s, lab, col, ls in lines:
        v = by_step[s].mean().values
        ax.plot(steps, v, color=col, lw=2, ls=ls, marker="o", ms=7, markeredgecolor=SURFACE, markeredgewidth=2,
                label=lab)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xticks(steps)
    ax.set_xlabel("Training step (frozen-backbone SupCon reference model)")
    ax.set_ylabel("Rank corr. with target utility")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.set_title("The utility signal is informative early and fades to zero", loc="left")
    save(fig, "fig4_oracle_over_training.png")

    piv = df.groupby(["target", "probe"])["rho_tgp_fullC"].mean().unstack()
    piv = piv.reindex(index=DOMAINS, columns=DOMAINS)
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    cmap = LinearSegmentedColormap.from_list("div", ["#e34948", "#f0efec", "#256abf"])
    fig, ax = plt.subplots(figsize=(4.8, 3.9))
    im = ax.imshow(piv.values, cmap=cmap, norm=TwoSlopeNorm(vmin=-0.55, vcenter=0, vmax=0.55))
    for i in range(4):
        for j in range(4):
            v = piv.values[i, j]
            ax.text(j, i, "—" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if (not np.isnan(v) and abs(v) > 0.35) else INK)
    ax.set_xticks(range(4), [SHORT[d] for d in DOMAINS])
    ax.set_yticks(range(4), [SHORT[d] for d in DOMAINS])
    ax.set_xlabel("Probe domain (C)")
    ax.set_ylabel("Held-out target domain")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("Rank corr. with target utility", color=INK2)
    cb.outline.set_visible(False)
    ax.set_title("The probe helps more when it resembles the target", loc="left")
    save(fig, "fig5_probe_target.png")


def utility_vs_hardness():
    us, hs = [], []
    for p in glob.glob("results/final/tgp/*/seed*/diag.npz"):
        d = np.load(p)
        for st in np.unique(d["step"]):
            m = d["step"] == st
            if m.sum() > 5:
                us.append(rankdata(d["util"][m]) / m.sum())
                hs.append(rankdata(1 - d["sim"][m]) / m.sum())
    u, h = np.concatenate(us), np.concatenate(hs)
    rho = spearmanr(u, h).statistic
    rng = np.random.default_rng(0)
    idx = rng.choice(len(u), size=min(4000, len(u)), replace=False)
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.scatter(h[idx], u[idx], s=8, color=BLUE, alpha=0.35, linewidths=0)
    ax.set_xlabel("Hardness rank within batch (1 = hardest)")
    ax.set_ylabel("Transfer-utility rank within batch")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_title("TGP and hardness pick different pairs\n", loc="left")
    ax.text(0, 1.035, f"Spearman ρ = {rho:.2f} over {len(u):,} scored pairs (12 frozen TGP runs)",
            transform=ax.transAxes, fontsize=8.5, color=INK2)
    save(fig, "fig6_utility_vs_hardness.png")


def lambda_selection():
    # From Runs 6-7: change when moving lambda to 0.1, on source val (decides) and on target (info only).
    pts = {"TGP": (0.05, 0.51), "SupCon-hard": (0.18, 0.43), "L2RW": (-0.27, 1.25),
           "SupCon": (-0.05, 0.54), "PCL": (0.13, -0.59)}
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    ax.axhline(0, color=MUTED, lw=1)
    ax.axvline(0, color=MUTED, lw=1)
    for k, (x, y) in pts.items():
        chosen_new = x > 0
        ax.scatter(x, y, s=60, color=BLUE if chosen_new else ORANGE, edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.annotate(k, (x, y), xytext=(6, 4), textcoords="offset points", fontsize=9, color=INK2)
    ax.set_xlabel("Source-val change from λ → 0.1 (points)  [used to choose]")
    ax.set_ylabel("Target change (points)  [not used]")
    ax.set_xlim(-0.4, 0.35)
    ax.set_ylim(-0.9, 1.5)
    ax.text(-0.39, -0.82, "blue: switched to λ 0.1\norange: kept the old λ", fontsize=8.5, color=INK2, va="bottom")
    ax.set_title("Source-val selection barely separates λ values", loc="left")
    save(fig, "fig7_lambda_selection.png")


if __name__ == "__main__":
    method_bars("results/final", "Frozen backbone: TGP is mid-pack", "fig1_frozen_results.png")
    seeds = method_bars("results/finetune_resnet18", "Fine-tuned backbone: all methods within 0.9 points",
                        "fig8_finetuned_results.png")
    print("fine-tuned figure uses seeds", seeds)
    probe_noise()
    oracle_figures()
    utility_vs_hardness()
    lambda_selection()
