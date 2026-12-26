"""Every number, table and figure of the paper, computed from the raw result files:  python docs/paper/build.py

Writes docs/paper/tables/*.tex, docs/paper/figures/*.pdf (+ .png) and docs/paper/numbers.tex (one macro per number used in the text).
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.join(HERE, "..", ".."))
PACS, OH = ["art_painting", "cartoon", "photo", "sketch"], ["art", "clipart", "product", "real_world"]
BLUE, ORANGE, AQUA, INK, GREY, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
numbers = {}


def load(folder):
    """{variant: {(target, seed): test accuracy in %}}"""
    out = {}
    for p in glob.glob(os.path.join(folder, "*", "*", "*", "seed*", "result.json")):
        with open(p) as f:
            r = json.load(f)
        c = r["config"]
        out.setdefault(os.path.relpath(p, folder).split(os.sep)[0], {})[c["target"], c["seed"]] = 100 * r["test_at_best_val"]
    return out


def seeds(v, targets):
    """{seed: mean over targets}; a seed counts only when complete"""
    return {s: float(np.mean([v[t, s] for t in targets])) for s in sorted({s for _, s in v}) if all((t, s) in v for t in targets)}


def diff(a, b, targets):
    x, y = seeds(a, targets), seeds(b, targets)
    return [x[s] - y[s] for s in x if s in y]


def ci(d):
    d = np.asarray(d, float)
    return d.mean(), stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5


def fmt(d, bold=False):
    m, h = ci(d)
    s = f"${m:+.2f}$ {{\\small $[{m - h:+.2f}, {m + h:+.2f}]$}}"
    return f"\\textbf{{{s}}}" if bold else s


def num(name, d):
    numbers[name] = fmt(d)


def write(name, text):
    os.makedirs(os.path.join(HERE, os.path.dirname(name)), exist_ok=True)
    with open(os.path.join(HERE, name), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def table(name, spec, head, rows):
    write(f"tables/{name}.tex", "\\begin{tabular}{" + spec + "}\n\\toprule\n" + " & ".join(head) + " \\\\\n\\midrule\n"
          + "\n".join("\\midrule" if r is None else " & ".join(r) + " \\\\" for r in rows) + "\n\\bottomrule\n\\end{tabular}\n")


# ---------------------------------------------------------------- data
dial, theory, confirm, ft = (load(f"results/{p}") for p in ("fixes/dial", "theory/weights", "fixes/confirm", "fixes/ft_oracle"))
won_p, won_o, ohm, ohf = (load(f"results/{p}") for p in ("weight_on/pacs", "weight_on/officehome", "officehome_frozen", "officehome_followup"))
judge_pacs = load("results/judge_labels")
shp = pd.concat(pd.read_csv(f) for f in glob.glob("headroom/results_tuned/shp/E1_runs_seed*.csv"))
shp_old = pd.concat(pd.read_csv(f) for f in glob.glob("headroom/results/shp/E1_runs_seed*.csv"))
shp_nat = pd.concat(pd.read_csv(f) for f in glob.glob("headroom/results_tuned/shp/E2_runs_seed*.csv"))
shp_judge = pd.concat(pd.read_csv(f) for f in glob.glob("headroom/results_judge/shp/runs_seed*.csv"))
points = json.load(open("results/weight_on/points_pacs.json")) + json.load(open("results/weight_on/points_officehome.json")) + json.load(open("headroom/results_tuned/shp/points.json"))


def pref(df, a, b, level):
    """Paired over the targets (seeds are averaged first)."""
    p = df[df.level == level].groupby(["method", "target"])["acc"].mean()
    return (p[a] - p[b]).values


# ---------------------------------------------------------------- Table 1: does source-only weighting beat random weights?
both = {v: {**dial[a], **theory[b]} for v, a, b in (("tgp", "tgp", "tgp"), ("random", "noise", "random_weights"), ("shuffled", "tgp_shuffled", "tgp_shuffled"))}
fresh = {v: {k: x for k, x in d.items() if k[1] not in (0, 1, 2)} for v, d in both.items()}
source = [("PACS, pairs, seeds 0--4", diff(dial["tgp"], dial["noise"], PACS)), ("PACS, pairs, seeds 10--14", diff(theory["tgp"], theory["random_weights"], PACS)),
          ("PACS, examples", diff(won_p["examples__tgp"], won_p["examples__noise"], PACS)),
          ("Office-Home, pairs, $\\lambda=0.3$", diff(ohm["tgp__lam0.3"], ohm["noise__lam0.3"], OH)), ("Office-Home, pairs", diff(ohm["tgp__lam1.0"], ohm["noise__lam1.0"], OH)),
          ("Office-Home, examples", diff(won_o["examples__tgp"], won_o["examples__noise"], OH))] + [
    (f"SHP, {100 * q:.0f}\\% flipped labels", pref(shp, "judge_transfer", "random", q)) for q in (0.0, 0.2, 0.4)]
num("tgpFresh", diff(fresh["tgp"], fresh["random"], PACS)), num("tgpAllTen", diff(both["tgp"], both["random"], PACS))
num("tgpDial", source[0][1]), num("tgpTheory", source[1][1])
num("confirmErm", diff(confirm["tgp"], confirm["erm"], PACS)), num("confirmShuf", diff(confirm["tgp"], confirm["tgp_shuffled"], PACS))
num("unitTgp", diff(theory["tgp_unit"], theory["tgp"], PACS))

# ---------------------------------------------------------------- Table 2: what a judge with target labels gains, and what the labels are worth directly
upper = [("PACS, pairs", won_p["pairs__perfect"], won_p["pairs__noise"], dial["erm_target"], PACS), ("PACS, examples", won_p["examples__perfect"], won_p["examples__noise"], dial["erm_target"], PACS),
         ("Office-Home, pairs", won_o["pairs__perfect_alt"], won_o["pairs__noise"], ohf["erm_target_full__lam1.0"], OH),
         ("Office-Home, examples", won_o["examples__perfect_alt"], won_o["examples__noise"], ohf["erm_target_full__lam1.0"], OH)]
rows = []
for name, p, r, d, T in upper:
    x, y = diff(p, r, T), diff(d, r, T)
    rows.append((name, x, y, [a / b for a, b in zip(x, y)]))
for q in (0.0, 0.2, 0.4):
    rows.append((f"SHP, {100 * q:.0f}\\% flipped labels", pref(shp, "perfect", "random", q), pref(shp, "target_only", "random", q), None))
table("upper", "lrrr", ["Setting", "Perfect judge", "Trained on the same labels", "Share"],
      [[n, fmt(x), fmt(y), "--" if s is None else f"{100 * np.mean(s):.0f}\\%"] for n, x, y, s in rows])
num("perfPacs", rows[0][1]), num("directPacs", rows[0][2]), num("perfOH", rows[2][1]), num("directOH", rows[2][2]), num("ftOracle", diff(ft["perfect__lam1.0"], ft["noise__lam1.0"], PACS))

# ---------------------------------------------------------------- Table 3: pairs or examples
rows3 = []
for ds, r, T in (("PACS", won_p, PACS), ("Office-Home", won_o, OH)):
    for j, lab in (("perfect", "perfect, as in the first runs"), ("perfect_alt", "perfect, other judge size"), ("tgp", "TGP")):
        a, b = (diff(r[f"{k}__{j}"], r[f"{k}__noise"], T) for k in ("pairs", "examples"))
        rows3.append([ds, lab, fmt(a), fmt(b), fmt(np.subtract(b, a), j == "perfect")])
    rows3.append(None)
    num("pairsExamples" + ("Pacs" if ds == "PACS" else "OH"), np.subtract(*[diff(r[f"{k}__perfect"], r[f"{k}__noise"], T) for k in ("examples", "pairs")]))
table("pairs_examples", "llrrr", ["Dataset", "Judge", "Pairs", "Examples", "Examples $-$ pairs"], rows3[:-1])

# ---------------------------------------------------------------- Table 4: tuning removes the gain of filtering
table("filtering", "rrrr", ["Flipped labels", "First grid", "Tuned per method", "Natural noise (tuned)"],
      [[f"{100 * q:.0f}\\%", fmt(pref(shp_old, "filter", "all", q)), fmt(pref(shp, "filter", "all", q)), f"{b}: {fmt(pref(shp_nat, 'filter', 'all', b))}" if b else ""]
       for q, b in ((0.0, "2+"), (0.1, "1.25-2"), (0.2, "1.0-1.25"), (0.3, ""), (0.4, ""))])
num("filterOld", pref(shp_old, "filter", "all", 0.4)), num("filterTuned", pref(shp, "filter", "all", 0.4))

# ---------------------------------------------------------------- Table 5: wrong labels only in the judge
per = shp_judge.assign(judge_flips=shp_judge.judge_flips.fillna(-1)).groupby(["train_flips", "method", "judge_flips", "target"])["acc"].mean()
rows5 = [["SHP", m, fmt((per[0.0, k, 0.2] - per[0.0, k, 0.0]).values), fmt((per[0.0, k, 0.4] - per[0.0, k, 0.0]).values)] for m, k in (("TGP", "tgp"), ("trained on the judge only", "judge_only"))]
done = sum(map(len, judge_pacs.values()))
if done == 140:
    rows5p = [["PACS", m, fmt(diff(judge_pacs[f"{k}__flip0.2"], judge_pacs[f"{k}__flip0"], PACS)), fmt(diff(judge_pacs[f"{k}__flip0.4"], judge_pacs[f"{k}__flip0"], PACS))]
                        for m, k in (("TGP", "tgp"), ("ERM + judge images as training data", "judge_ce"))]
    for k in ("0", "0.2", "0.4"):
        num("judgePacs" + {"0": "A", "0.2": "B", "0.4": "C"}[k], diff(judge_pacs[f"tgp__flip{k}"], judge_pacs["random"], PACS))
    fall = {k: diff(judge_pacs[f"{k}__flip0.4"], judge_pacs[f"{k}__flip0"], PACS) for k in ("tgp", "judge_ce")}
    num("judgeTgpFall", fall["tgp"]), num("judgeCeFall", fall["judge_ce"]), num("judgeGap", np.subtract(fall["tgp"], fall["judge_ce"]))
    for name, v in (("judgeLossTgp", "tgp__flip0"), ("judgeLossRand", "random"), ("judgeLossCe", "judge_ce__flip0")):  # final loss on the judge images, true labels
        files = glob.glob(f"results/judge_labels/{v}/*/*/seed*/result.json")
        assert len(files) == 20
        numbers[name] = f"{np.mean([json.load(open(f))['history'][-1]['judge_loss_true'] for f in files]):.2f}"
table("judge_labels", "llrr", ["Dataset", "Method", "20\\% wrong", "40\\% wrong"], rows5)
table("judge_labels_pacs", "llrr", ["Dataset", "Method", "20\\% wrong", "40\\% wrong"], rows5p)
num("judgeShpTgp", (per[0.0, "tgp", 0.4] - per[0.0, "tgp", 0.0]).values), num("judgeShpOnly", (per[0.0, "judge_only", 0.4] - per[0.0, "judge_only", 0.0]).values)

# ---------------------------------------------------------------- averaging the fine-tuned models (evaluation only, scripts/average_models.py)
AVG = {"single: all methods": "one model, mean over all 96", "single: ERM": "one ERM model, mean over 3 seeds", "weights: 8 methods, 1 seed": "weights of 8 methods averaged (one network)",
       "probs: 8 methods, 1 seed": "predictions of 8 methods averaged", "probs: ERM, 3 seeds": "predictions of 3 ERM models averaged",
       "probs: 3 methods, 3 seeds": "predictions of ERM, SupCon and TGP averaged", "probs: all": "predictions of all 24 models averaged"}
with open("docs/results/fixes/average_models.txt", encoding="utf-8") as f:
    text = f.read().split("final weights")[1].split("EMA weights")[0].splitlines()
with open("docs/results/26dec/average_erm8.txt", encoding="utf-8") as f:
    erm8 = f.read().split("final weights (main)")[1].split("EMA weights")[0]
k8 = "probs: ERM, 8 seeds"
text.append(next(x for x in erm8.splitlines() if x.startswith(k8)))
AVG = {k: v for a in AVG for k, v in ([(a, AVG[a])] + ([(k8, "predictions of 8 ERM models averaged")] if a == "probs: ERM, 3 seeds" else []))}
pick = {k: np.array([float(z) for z in next(x for x in text if x.startswith(k))[len(k):].split()[:4]]) for k in ("probs: 8 methods, 1 seed", k8)}
num("avgEight", pick["probs: 8 methods, 1 seed"] - pick[k8])  # over the 4 targets
table("averaging", "lrrrrr", ["PACS, fine-tuned", "Art", "Cartoon", "Photo", "Sketch", "Average"], [[l, *next(x for x in text if x.startswith(k))[len(k):].split()] for k, l in AVG.items()])

# ---------------------------------------------------------------- 26 December: stronger weights, class mix, more judge domains
mix, strong = load("results/dec26/A/pacs"), {d: load(f"results/dec26/B/{d}") for d in ("pacs", "officehome")}
assert sum(map(len, mix.values())) == 240 and sum(len(v) for d in strong.values() for v in d.values()) == 200
rowsB, stronger = [], []
for d, lab, T, one in (("pacs", "PACS", PACS, rows[1]), ("officehome", "Office-Home", OH, rows[3])):
    rowsB.append([lab, "1", fmt(one[1]), fmt(one[2]), f"{100 * np.mean(one[3]):.0f}\\%"])
    for lam in ("3", "10"):
        a, b = diff(strong[d][f"perfect__lam{lam}"], strong[d][f"random__lam{lam}"], T), diff(strong[d]["direct"], strong[d][f"random__lam{lam}"], T)
        share = [100 * x / y for x, y in zip(a, b)]
        m, h = ci(share)
        rowsB.append(["", lam, fmt(a), fmt(b), f"{m:.0f}\\% {{\\small $[{m - h:.0f}, {m + h:.0f}]$}}"])
        num(f"strong{'Pacs' if d == 'pacs' else 'OH'}{'Three' if lam == '3' else 'Ten'}", a)
        stronger.append((f"{lab}, examples, $\\lambda={lam}$", a))
    if d == "pacs":  # lambda 30 and 100, added later (LAMBDA_EXT.md): 'direct' at the same lambda
        far = load("results/lambda_ext/L/pacs")
        assert sum(map(len, far.values())) == 120
        for lam, word in (("30", "Thirty"), ("100", "Hundred")):
            a, b, b1 = (diff(far[x] if x in far else strong[d][x], far[f"random__lam{lam}"], T) for x in (f"perfect__lam{lam}", f"direct__lam{lam}", "direct"))
            share, share1 = [100 * x / y for x, y in zip(a, b)], [100 * x / y for x, y in zip(a, b1)]
            (m, h), (m1, h1) = ci(share), ci(share1)
            rowsB.append(["", lam + "$^*$", fmt(a), fmt(b), f"{m:.0f}\\% {{\\small $[{m - h:.0f}, {m + h:.0f}]$}}"])
            num("strongPacs" + word, a)
            numbers["share" + word], numbers["shareOne" + word] = (f"{x:.0f}\\% {{\\small $[{x - y:.0f}, {x + y:.0f}]$}}" for x, y in ((m, h), (m1, h1)))
            stronger.append((f"{lab}, examples, $\\lambda={lam}$", a))
table("strength", "lrrrr", ["Dataset", "$\\lambda$", "Perfect judge", "Trained on the same labels", "Share"], rowsB)
table("classmix", "lrr", ["Difference", "Pairs", "Examples"],
      [[lab, *[fmt(diff(mix[f"{k}__{a}"], mix[f"{k}__{b}"], PACS)) for k in ("pairs", "examples")]] for lab, a, b in (
          ("perfect judge $-$ random", "perfect", "random"), ("class part only $-$ random", "class_only", "random"), ("perfect judge $-$ part within classes", "perfect", "within_class"),
          ("part within classes $-$ random", "within_class", "random"), ("known class mix, no judge $-$ random", "class_prior", "random"))])
num("withinPairs", diff(mix["pairs__within_class"], mix["pairs__random"], PACS)), num("classPairs", diff(mix["pairs__class_only"], mix["pairs__random"], PACS))
num("priorPairs", diff(mix["pairs__class_prior"], mix["pairs__random"], PACS))
num("withinExamples", diff(mix["examples__within_class"], mix["examples__random"], PACS)), num("classExamples", diff(mix["examples__class_only"], mix["examples__random"], PACS))
content = load("results/fixes/pair_content")  # Hyder's 160 runs, seeds 20-29
assert sum(map(len, content.values())) == 160
gain_c, gain_w = (diff(content[f"perfect_{k}"], content[f"noise_{k}"], PACS) for k in ("correct", "wrong"))
num("contentCorrect", gain_c), num("contentWrong", gain_w), num("contentGap", np.subtract(gain_c, gain_w)), num("contentRandom", diff(content["noise_correct"], content["noise_wrong"], PACS))
table("content", "lrrrrrr", ["Weights and pairs", "Art", "Cartoon", "Photo", "Sketch", "Average", "$-$ random"],
      [[l, *[f"{np.mean([x for (t, _), x in content[v].items() if t == d]):.2f}" for d in PACS], f"{np.mean(list(seeds(content[v], PACS).values())):.2f}", "" if g is None else fmt(g)]
       for l, v, g in (("perfect judge, correct pairs", "perfect_correct", gain_c), ("random weights, correct pairs", "noise_correct", None), ("perfect judge, wrong-class pairs", "perfect_wrong", gain_w), ("random weights, wrong-class pairs", "noise_wrong", None))])
more = [json.load(open(p)) for p in glob.glob("results/dec26/C/seed*.json")]
assert len(more) == 30
more = pd.DataFrame([{"target": p["target"], "method": m, "acc": v["acc"], "agree": np.mean(v["agreement"]) if v["agreement"] else np.nan, "first": (v["agreement"] or [np.nan])[0], "last": (v["agreement"] or [np.nan])[-1]}
                     for p in more for m, v in p["methods"].items()]).groupby(["method", "target"]).mean()


def moreD(a, b, col="acc"):
    return (more.loc[a, col] - more.loc[b, col]).values


table("morejudges", "rrrr", ["Judge subreddits", "Agreement", "TGP $-$ random weights", "TGP $-$ training on the extra pairs"],
      [[k, f"{more.loc[f'tgp_unseen_{k}', 'agree'].mean():.2f}", fmt(moreD(f"tgp_unseen_{k}", "random")), fmt(moreD(f"tgp_unseen_{k}", f"all_plus_{k}"))] for k in "1248"])
num("moreRandom", moreD("tgp_unseen_8", "random")), num("morePlus", moreD("tgp_unseen_8", "all_plus_8")), num("moreAgree", moreD("tgp_unseen_8", "tgp_unseen_1", "agree"))
numbers["agreeFirst"], numbers["agreeLast"] = (f"${more.loc['tgp_unseen_8', c].mean():.2f}$" for c in ("first", "last"))

# ---------------------------------------------------------------- gap check, step 2 and the replay of Job C (branch gap-check)
def tuned(folder, n):
    x = pd.DataFrame([r for p in glob.glob(f"results/gap/{folder}/*.json") for r in json.load(open(p))])
    assert len(x) == n and not x.duplicated(["setting", "target", "seed", "method"]).any()
    return x.groupby(["setting", "method", "target"])["acc"].mean()


g2, gall, st2 = tuned("gap/shp_ratio2", 240), tuned("gap/shp_all_ratios", 240), tuned("methods", 480)


def dg(x, setting, a, b):
    return (x[setting, a] - x[setting, b]).values


for s, w in (("narrow", "Narrow"), ("broad", "Broad")):
    num("gap" + w, dg(g2, s, "source_plus_target", "source_only")), num("gapAll" + w, dg(gall, s, "source_plus_target", "source_only"))
    for a, b, nm in (("tgp_unseen", "random", "UnseenRandom"), ("tgp_fixed", "random", "FixedRandom"), ("tgp_unseen", "source_only", "UnseenAll"), ("tgp_unseen", "all_plus_judges", "UnseenPlus"),
                     ("tgp_fixed", "random_soft", "FixedSoft"), ("tgp_fixed", "source_only", "FixedAll"), ("tgp_fixed", "all_plus_judges", "FixedPlus"), ("all_plus_judges", "source_only", "PlusAll"),
                     ("tgp_original", "random", "OrigRandom")):
        num("two" + w + nm, dg(st2, s, a, b))
labels2 = {"source_only": "plain training", "random_soft": "random weights, mild rule", "all_plus_judges": "plain training + judge pairs", "source_plus_target": "plain training + target half$^\\dagger$",
           "tgp_original": "TGP, judge from the training subreddits", "tgp_unseen": "TGP, 8 unseen judge subreddits", "tgp_fixed": "TGP, corrected, 8 unseen judge subreddits"}
table("steptwo", "lrr", ["Gain over random weights", "Narrow: 1 training subreddit", "Broad: 5 training subreddits"], [[l, fmt(dg(st2, "narrow", m, "random")), fmt(dg(st2, "broad", m, "random"))] for m, l in labels2.items()])
why = pd.read_csv("results/gap/why/runs.csv").pivot_table(index="target", columns="method")
for c, nm in (("source_val", "whyVal"), ("judge_loss", "whyJudge"), ("other_judge_loss", "whyOther"), ("distance", "whyDist")):
    x = (why[c]["tgp_unseen_8"] - why[c]["random"]).values
    m, h = ci(x)
    numbers[nm] = fmt(x) if c == "source_val" else f"${m:+.3f}$ {{\\small $[{m - h:+.3f}, {m + h:+.3f}]$}}" if "loss" in c else fmt(x)
numbers["whyDistTgp"], numbers["whyDistRand"] = (f"{why['distance'][k].mean():.2f}" for k in ("tgp_unseen_8", "random"))

hh = pd.DataFrame([r for p in glob.glob("results/gap/gap/hh/*.json") for r in json.load(open(p))])
assert len(hh) == 80
for s, over, nm in (("helpful to harmless", "seed", "Harmless"), ("harmless to helpful", "target", "Helpful")):
    x = hh[hh.setting == s].groupby(["method", over])["acc"].mean()
    num("hh" + nm, (x["source_plus_target"] - x["source_only"]).values)
    numbers["hhAcc" + nm] = f"{x['source_only'].mean():.1f}"

# ---------------------------------------------------------------- appendix tables
order = ["erm_target", "perfect", "mix0.7", "mix0.4", "mix0.2", "mix0.1", "tgp_shuffled", "noise", "erm", "supcon", "tgp"]
label = {"erm_target": "trained on the labelled target half", "perfect": "perfect judge", "tgp_shuffled": "TGP, shuffled", "noise": "random weights", "erm": "ERM", "supcon": "uniform weights (SupCon)",
         "tgp": "TGP", **{f"mix{x}": f"blurred perfect judge, {x}" for x in ("0.7", "0.4", "0.2", "0.1")}}
table("dial", "lrrrrrr", ["Weights", "Art", "Cartoon", "Photo", "Sketch", "Average", "$-$ random"],
      [[label[v], *[f"{np.mean([x for (t, _), x in dial[v].items() if t == d]):.2f}" for d in PACS], f"{np.mean(list(seeds(dial[v], PACS).values())):.2f}", "" if v == "noise" else fmt(diff(dial[v], dial["noise"], PACS))] for v in order])
tn = {"random_weights": "random weights", "tgp": "TGP", "tgp_shuffled": "TGP, shuffled", "noise_judge": "judge without information", "tgp_unit": "TGP, gradient size removed",
      "noise_judge_unit": "no-information judge, gradient size removed", "erm": "ERM"}
table("theory", "lrrrrrr", ["Weights", "Art", "Cartoon", "Photo", "Sketch", "Average", "$-$ random"],
      [[tn[v], *[f"{np.mean([x for (t, _), x in theory[v].items() if t == d]):.2f}" for d in PACS], f"{np.mean(list(seeds(theory[v], PACS).values())):.2f}", "" if v == "random_weights" else fmt(diff(theory[v], theory["random_weights"], PACS))] for v in tn])
table("confirm", "lrrrrr", ["Method", "Art", "Cartoon", "Photo", "Sketch", "Average"],
      [[tn.get(v, v), *[f"{np.mean([x for (t, _), x in confirm[v].items() if t == d]):.2f}" for d in PACS], f"{np.mean(list(seeds(confirm[v], PACS).values())):.2f}"] for v in ("erm", "tgp", "tgp_shuffled")])
table("ohmain", "lrrrrrr", ["Weights ($\\lambda=1$)", "Art", "Clipart", "Product", "Real", "Average", "$-$ random"],
      [[l, *[f"{np.mean([x for (t, _), x in r[v].items() if t == d]):.2f}" for d in OH], f"{np.mean(list(seeds(r[v], OH).values())):.2f}", "" if v == "noise__lam1.0" else fmt(diff(r[v], ohm["noise__lam1.0"], OH))]
       for l, r, v in (("trained on the labelled target half", ohf, "erm_target_full__lam1.0"), ("perfect judge, whole half", ohf, "perfect_full__lam1.0"), ("perfect judge, 128 images", ohm, "perfect__lam1.0"),
                       ("random weights", ohm, "noise__lam1.0"), ("TGP", ohm, "tgp__lam1.0"), ("TGP, shuffled", ohm, "tgp_shuffled__lam1.0"), ("uniform weights (SupCon)", ohm, "supcon__lam1.0"),
                       ("ERM, class-balanced batches", ohm, "erm"), ("ERM, ordinary batches", ohm, "erm_random"))])
table("shp", "rrrrrrr", ["Flipped", "all", "random", "filter", "TGP", "perfect", "target only"],
      [[f"{100 * q:.0f}\\%", *[f"{shp[(shp.level == q) & (shp.method == m)].groupby('target').acc.mean().mean():.2f}" for m in ("all", "random", "filter", "judge_transfer", "perfect", "target_only")]] for q in sorted(shp.level.unique())])
perfect = [p for p in points if p["judge"] != "tgp"]
numbers["rhoAll"] = f"${stats.spearmanr([p['cosine_100'] for p in perfect], [p['gain'] for p in perfect]).statistic:+.2f}$"
img = [p for p in perfect if p["dataset"] != "shp"]
numbers["rhoImages"] = f"${stats.spearmanr([p['cosine_100'] for p in img], [p['gain'] for p in img]).statistic:+.2f}$"

# every prediction fixed before its runs: (where, prediction, result, outcome). "part" = the tests give different answers
G = {k: numbers[k] for k in numbers}
P = [("Project proposal", "usefulness for a third domain is a better weight than feature distance", "$+0.12$ {\\small $[-0.48, +0.72]$} (corrected code, 10 seeds)", "failed"),
     ("Fine-tuned PACS, new seeds", "TGP keeps its early lead over ERM and shuffled TGP", f"{G['confirmErm']}; {G['confirmShuf']}", "failed"),
     ("Gradient size, PACS", "removing gradient size improves TGP", G["unitTgp"], "failed"),
     ("", "under ERM the domains' gradients cancel more and more", "ratio 0.82 to 0.65", "held"),
     ("", "the pooled gradient ends up smaller than the judge gap", "in all 12 cases", "held"),
     ("", "with very weak weights, TGP agrees with ERM as much as a second ERM seed does", "93.4\\% against 91.5\\%", "held"),
     ("Pairs or examples", "a perfect judge gains much more with examples: PACS", G["pairsExamplesPacs"], "failed"),
     ("", "the same: Office-Home", G["pairsExamplesOH"], "unclear (small)"),
     ("", "a source judge gives no real gain", "no interval above 0", "held"),
     ("", "more early alignment, more gain", f"rank correlation {G['rhoAll']}", "failed"),
     ("Wrong judge labels", "TGP gets worse with its judge: SHP", G["judgeShpTgp"], "held"),
     ("", "the same: PACS", G["judgeTgpFall"], "failed"),
     ("Class mix, PACS", "the class part of the weights helps: pairs", G["classPairs"], "failed"),
     ("", "the same: examples", G["classExamples"], "unclear"),
     ("", "the class mix without a judge helps less, or not at all", f"{G['priorPairs']} (pairs)", "held"),
     ("Wrong pairs, PACS", "the perfect judge gains less with wrong pairs", G["contentGap"], "held"),
     ("Narrow training, SHP", "TGP with unseen judges beats random weights", G["twoNarrowUnseenRandom"], "failed"),
     ("", "corrected TGP beats random weights", G["twoNarrowFixedRandom"], "held"),
     ("", "TGP with unseen judges does not beat training on the judge", G["twoNarrowUnseenPlus"], "held"),
     ("", "broad training: corrected TGP and random weights are level", G["twoBroadFixedRandom"], "held"),
     ("Why below random, SHP", "TGP has lower accuracy on its training subreddits", G["whyVal"], "held"),
     ("", "TGP has a lower loss on its judge pairs", G["whyJudge"], "held"),
     ("", "TGP ends further from the plainly trained model", G["whyDist"], "held")]
table("predictions", "@{}" + "".join(f">{{\\raggedright\\arraybackslash}}p{{{w}\\linewidth}}" for w in (0.15, 0.37, 0.26, 0.11)) + "@{}", ["Test", "Prediction", "Result", "Outcome"], P)
print("predictions:", pd.Series([x[3].split(":")[0] for x in P]).value_counts().to_dict())

# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.size": 8, "font.family": "sans-serif", "axes.edgecolor": GREY, "axes.linewidth": 0.6, "text.color": INK, "axes.labelcolor": INK, "xtick.color": GREY, "ytick.color": INK,
                     "xtick.major.width": 0.6, "ytick.major.width": 0, "pdf.fonttype": 42})


def finish(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, "figures", f"{name}.{ext}"), bbox_inches="tight", dpi=200)
    plt.close(fig)


def bare(ax, grid):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def plain(s):
    return s.replace("\\%", "%").replace("--", "–").replace("$\\lambda=", "λ = ").replace("$", "")


source.append(("SHP, 8 unseen judges", moreD("tgp_unseen_8", "random")))
targets_b = [(n, x) for n, x, _, _ in rows]
targets_b = targets_b[:2] + [x for x in stronger if x[0].startswith("PACS")] + targets_b[2:4] + [x for x in stronger if x[0].startswith("Office")] + targets_b[4:]
fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.1), gridspec_kw={"wspace": 0.9})
for ax, data, color, title in ((axes[0], source, BLUE, "(a) Source judge (TGP) − random"),
                               (axes[1], targets_b, ORANGE, "(b) Judge with target labels − random")):
    for i, (n, d) in enumerate(data):
        m, h = ci(d)
        ax.errorbar(m, i, xerr=h, color=color, elinewidth=1.4, capsize=2.5, capthick=1.4, marker="o", ms=4.5)
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set_yticks(range(len(data)), [plain(n) for n, _ in data])
    ax.invert_yaxis()
    ax.set_title(title, fontsize=8, loc="left", x=-0.0)
    ax.set_xlabel("points of target accuracy")
    bare(ax, "x")
    ax.set_xlim(*((-7, 5) if ax is axes[0] else (-1.5, 9)))
finish(fig, "fig_main")

fig, ax = plt.subplots(figsize=(3.3, 2.5))
for ds, lab, color in (("pacs", "PACS", BLUE), ("officehome", "Office-Home", ORANGE), ("shp", "Reddit (SHP)", AQUA)):
    for kind, mark in (("pairs", "s"), ("examples", "o")):
        x = [p for p in perfect if p["dataset"] == ds and p["weight_on"] == kind]
        ax.plot([p["cosine_100"] for p in x], [p["gain"] for p in x], mark, color=color, ms=6.5, mec="white", mew=1)
    ax.plot([], [], "o", color=color, ms=6, label=lab)
ax.plot([], [], "s", color=GREY, ms=5.5, label="weighted pairs"), ax.plot([], [], "o", color=GREY, ms=6, label="weighted examples")
ax.axhline(0, color=GREY, lw=0.8)
ax.set_xlabel("alignment with the judge at step 100 (cosine)"), ax.set_ylabel("gain over random weights (points)")
ax.set_xlim(0, 1), ax.set_ylim(-0.6, 3.4)
bare(ax, "y")
ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.45, 1.32), ncol=2, handletextpad=0.2, columnspacing=1)
finish(fig, "fig_alignment")

rho = {}
for v in ("noise", "mix0.1", "mix0.2", "mix0.4", "mix0.7", "tgp"):
    rho[v] = np.mean([json.load(open(p))["score_vs_oracle_rho"] for p in glob.glob(f"results/fixes/dial/{v}/*/*/seed*/result.json")])
rho["perfect"] = 1.0
fig, ax = plt.subplots(figsize=(3.3, 2.5))
x = ["noise", "mix0.1", "mix0.2", "mix0.4", "mix0.7", "perfect"]
for vs, color, lab in ((x, BLUE, "perfect judge, blurred with noise"), (["tgp"], ORANGE, "TGP")):
    m, h = zip(*[ci(list(seeds(dial[v], PACS).values())) for v in vs])
    ax.errorbar([rho[v] for v in vs], m, yerr=h, color=color, lw=1.6, elinewidth=1.2, marker="o", ms=6, mec="white", mew=1, label=lab)
e = ci(list(seeds(dial["erm"], PACS).values()))[0]
ax.axhline(e, color=GREY, lw=0.8, ls=(0, (4, 3)))
ax.text(1.0, e - 0.12, "ERM", color=GREY, fontsize=7, ha="right", va="top")
ax.set_xlabel("agreement of the scores with the true usefulness (ρ)"), ax.set_ylabel("target accuracy, PACS (%)")
bare(ax, "y")
ax.legend(frameon=False, fontsize=7, loc="upper left")
finish(fig, "fig_dial")

write("numbers.tex", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in numbers.items()))
print(f"wrote {len(numbers)} numbers; wrong-label judge on PACS: {done}/140 runs")
for k, v in numbers.items():
    print(f"  {k:<18} {v}")
