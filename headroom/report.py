"""Tables, decision rules and figures from headroom/results/<dataset>/*.csv.

    python -m headroom.report shp [--smoke]
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

from .core import METHODS
from .experiments import OUT

RULES = ["always all", "always filter", "sign", "sign_avg", "cautious"]


def read(folder, pattern):
    files = sorted(glob.glob(os.path.join(folder, pattern)))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else None


def interval(x):
    """Mean and 95% t-interval half-width over target domains."""
    x = np.asarray(x, dtype=float)
    return x.mean(), stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / len(x) ** 0.5 if len(x) > 1 else np.nan


def show(m, h):
    return f"{m:+.2f} [{m - h:+.2f}, {m + h:+.2f}]"


def per_target(runs, value="acc"):
    """Seed mean for every (level, method, target)."""
    return runs.groupby(["level", "method", "target"], sort=False)[value].mean()


def accuracy_table(runs):
    t = per_target(runs).groupby(["level", "method"], sort=False).mean().unstack("method")[METHODS]
    return t.round(2)


def gains(runs):
    """Gain over 'all' per level and method: rows with mean and half-width over targets."""
    p, rows = per_target(runs).unstack("method"), []
    for lv in p.index.get_level_values("level").unique():
        for m in METHODS[1:]:
            mean, half = interval(p.loc[lv][m] - p.loc[lv]["all"])
            rows.append({"level": lv, "method": m, "gain": mean, "half": half})
    return pd.DataFrame(rows)


def decisions(runs, pred):
    """One row per (level, target, seed): true gain, predictions, and the accuracy each rule ends up with."""
    acc = runs.pivot_table(index=["level", "target", "seed"], columns="method", values="acc", sort=False)
    g = pred.groupby(["level", "target", "data_seed", "train_seed"]).agg(p=("diff", "mean"), lower=("lower_bound", "first"))
    rows = []
    for (lv, t, s), a in acc.iterrows():
        ds = s if ((pred["data_seed"] == s).any()) else 0  # E2: one predictor for all seeds
        one, five = g.loc[(lv, t, ds, s)], g.loc[(lv, t, ds)]["p"].mean()
        use = {"always all": False, "always filter": True, "sign": one["p"] > 0, "sign_avg": five > 0, "cautious": one["lower"] > 0}
        row = {"level": lv, "target": t, "seed": s, "true": a["filter"] - a["all"], "pred": one["p"], "pred_avg": five, "lower": one["lower"]}
        for r in RULES:
            row[f"{r}|acc"], row[f"{r}|use"] = a["filter"] if use[r] else a["all"], float(use[r])
            row[f"{r}|regret"] = max(a["filter"], a["all"]) - row[f"{r}|acc"]
        rows.append(row)
    return pd.DataFrame(rows)


def rule_table(dec):
    rows = []
    for lv, d in [*dec.groupby("level", sort=False), ("all levels", dec)]:
        for r in RULES:
            by = d.assign(gain=d[f"{r}|acc"] - d["always all|acc"]).groupby("target")
            m, h = interval(by["gain"].mean())
            rows.append({"level": lv, "rule": r, "accuracy": round(d[f"{r}|acc"].mean(), 2), "gain over all [95% CI]": show(m, h),
                         "worst target": round(by["gain"].mean().min(), 2), "chose filter": f"{100 * d[f'{r}|use'].mean():.0f}%",
                         "regret": round(d[f"{r}|regret"].mean(), 2)})
    return pd.DataFrame(rows)


def prediction_table(dec):
    rows = []
    for lv, d in dec.groupby("level", sort=False):
        rows.append({"level": lv, "true gain": round(d["true"].mean(), 2), "predicted": round(d["pred"].mean(), 2),
                     "SD of prediction over seeds": round(d.groupby("target")["pred"].std().mean(), 2),
                     "sign right": f"{(np.sign(d['true']) == np.sign(d['pred'])).sum()}/{len(d)}",
                     "sign right (avg of 5)": f"{(np.sign(d['true']) == np.sign(d['pred_avg'])).sum()}/{len(d)}"})
    return pd.DataFrame(rows)


def md(df, index=False):
    df = df.reset_index() if index else df
    cells = [[str(c) for c in df.columns]] + [[f"{v:.2f}" if isinstance(v, float) else str(v) for v in r] for r in df.itertuples(index=False)]
    return "\n".join(["| " + " | ".join(cells[0]) + " |", "|" + "---|" * len(cells[0])] + ["| " + " | ".join(r) + " |" for r in cells[1:]])


def section(folder, exp):
    runs, pred = read(folder, f"{exp}_runs_seed*.csv"), read(folder, f"{exp}_predictor_seed*.csv")
    if runs is None:
        return None
    g = gains(runs)
    wide = g.assign(text=[show(a, b) for a, b in zip(g["gain"], g["half"])]).pivot(index="level", columns="method", values="text")
    wide = wide.loc[runs["level"].unique(), METHODS[1:]]
    parts = [f"**Accuracy (%), mean over {runs['target'].nunique()} targets and {runs['seed'].nunique()} seeds**\n\n" + md(accuracy_table(runs), True),
             "**Gain over `all` (points), 95% t-interval over targets**\n\n" + md(wide, True)]
    dec = None
    if pred is not None and set(pred["level"]) == set(runs["level"]):
        dec = decisions(runs, pred)
        dec.to_csv(os.path.join(folder, f"{exp}_decisions.csv"), index=False)
        parts += ["**E3: predicted against true gain of `filter` over `all`**\n\n" + md(prediction_table(dec)),
                  "**E3: decision rules**\n\n" + md(rule_table(dec))]
    return "\n\n".join(parts), g, dec


def figures(folder, name, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e5e1",
                         "axes.axisbelow": True, "legend.frameon": False, "font.size": 10, "axes.titleweight": "bold", "axes.titlesize": 11})
    style = {"filter": ("#2a78d6", "-"), "judge_transfer": ("#eb6834", "-"), "judge_mixed": ("#1baf7a", "-"), "perfect": ("#52514e", "--")}
    label = {"filter": "filter", "judge_transfer": "judge_transfer (TGP)", "judge_mixed": "judge_mixed", "perfect": "perfect (uses target labels)"}

    def save(fig, stem):
        fig.savefig(os.path.join(folder, f"{stem}.png"), dpi=170, bbox_inches="tight")
        plt.close(fig)
    for exp, xlabel, stem in (("E1", "Share of labels flipped (%)", "fig1_gain_vs_noise"), ("E2", "Score-ratio band of the training pairs", "fig3_gain_vs_band")):
        if exp not in results:
            continue
        g = results[exp][1]
        fig, ax = plt.subplots(figsize=(6, 3.8))
        for k, (m, (c, ls)) in enumerate(style.items()):
            d = g[g["method"] == m]
            x = (100 * d["level"].astype(float) if exp == "E1" else np.arange(len(d))) + (k - 1.5) * (0.5 if exp == "E1" else 0.07)
            ax.errorbar(x, d["gain"], yerr=d["half"], color=c, ls=ls if exp == "E1" else "none", marker="o", ms=5, capsize=2.5, lw=1.8, label=label[m])
        ax.axhline(0, color="#52514e", lw=1)
        if exp == "E2":
            ax.set_xticks(range(g["level"].nunique()), list(g["level"].unique()))
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Gain over training on all (points)")
        ax.set_title(f"{name.upper()}: gain over plain training", loc="left")
        ax.legend(fontsize=8.5)
        save(fig, stem)
    have = [(e, r[2]) for e, r in results.items() if r[2] is not None]
    if have:
        fig, ax = plt.subplots(figsize=(4.8, 4.5))
        for (e, dec), mark in zip(have, "os"):
            p = dec.groupby(["level", "target"], sort=False)[["pred", "true"]].mean().reset_index()
            order = list(dec["level"].unique())
            c = [order.index(v) / max(1, len(order) - 1) for v in p["level"]]
            ax.scatter(p["pred"], p["true"], c=c, cmap="Blues", vmin=-0.5, vmax=1, marker=mark, s=34, edgecolor="#52514e", linewidth=0.6,
                       label={"E1": "added noise (darker = more)", "E2": "ratio band (darker = higher)"}[e])
        ax.axhline(0, color="#52514e", lw=1)
        ax.axvline(0, color="#52514e", lw=1)
        ax.set_xlabel("Gain predicted from source domains (points)")
        ax.set_ylabel("True gain on the target (points)")
        ax.set_title(f"{name.upper()}: predicted vs true gain of filtering", loc="left")
        ax.legend(fontsize=8.5)
        save(fig, "fig2_predicted_vs_true")


def build(name, smoke=False):
    folder = os.path.join(OUT, "smoke" if smoke else "", name)
    results = {e: r for e in ("E1", "E2") if (r := section(folder, e))}
    text = "\n\n".join(f"### {name.upper()} {e}\n\n{r[0]}" for e, r in results.items())
    with open(os.path.join(folder, "tables.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    figures(folder, name, results)
    return text


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=["shp", "hh"])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    print(build(a.name, a.smoke))
