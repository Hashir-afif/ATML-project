# Why was Reddit negative? Gap check, then narrow training with new judges

**Status:** step 1 is done (results at the end); step 2 and the replay are done too. The plan was fixed on 26 December 2026, before any run (commit 8e946c6). This is a **follow-up planned after seeing negative Reddit results**, including Job C. It does not replace them:
Job C stays in the paper, and this gets its own table. Linear model, frozen features of Job C, learning rate tuned for every method on the training subreddits' held-out pairs only.

**Question:** did weighting fail on Reddit because there was nothing to gain, because the votes were noisy, or because the judge knew nothing new?

**What Job C already says:** with broad training (5 subreddits), 8 judge subreddits that are never trained on still leave TGP 1.45 points below random weights. So "the judge knew nothing new" is not enough by itself.

## Data

SHP. Only pairs with score ratio >= 2 and at most 5 pairs per post, for training, judging, choosing rates and testing. Targets: the 6 pilot subreddits. Halves of each target and the reserved prompts are the same as before.
- **broad**: train on the other 5 subreddits. **narrow**: train on one of them, a different one for each of the 5 seeds.
- Judges: the 8 subreddits of Job C, 400 pairs each. Never trained on by TGP, never targets.
- Every method trains on the same source pairs: a fifth of the prompts is always left out, because `tgp_original` needs it.

## Step 1: is there a gap? (uses target labels, analysis only)

| Method | Trains on |
|---|---|
| `source_only` | the training subreddits |
| `source_plus_target` | the same + the labelled target half, every pair equally likely. **Main gap = this - `source_only`** |
| `half_target` | the same, but half of every batch is target data (secondary) |
| `target_only` | only the labelled target half (secondary) |

The secondary rows show whether the main gap is small only because the target is a small part of the batch. The same check runs on **all score ratios** (secondary), to see what the ratio filter changes. That version also has
its own test pairs, so compare gaps, not accuracies. Intervals: over the 6 targets, after averaging seeds.

**HH-RLHF:** the same check with its existing features, helpful to harmless (1 target, interval over seeds) and harmless to helpful (3 targets).

**Rule for "narrow", main gap:**
- interval includes 0, or the mean is below 1.5 points: Reddit cannot answer the question. Do not run step 2 here.
- otherwise: step 2 can run, **after the team has seen step 1**.

## Step 2: does a new judge help? (480 tuned runs, NOT started before a person says so)

| Method | |
|---|---|
| `source_only`, `random` | plain training; random weights |
| `all_plus_judges` | plain training on the same pairs + the 3,200 judge pairs, every pair equally likely |
| `source_plus_target` | as in step 1, analysis only |
| `tgp_original` | judge = reserved pairs of the training subreddits, one per step in turn; in broad, that subreddit is not in the batch of this step |
| `tgp_unseen` | judge gradient c = average over the 8 unseen subreddits |
| `tgp_fixed` | as `tgp_unseen`, but usefulness against (H + 0.1 trace(H)/d I)^-1 c, with H the logistic-loss Hessian on 2,500 training pairs, refreshed every 200 steps; weight = 0.5 + 0.5 min(w, 3) |
| `random_soft` | **our addition:** random scores with the weight rule of `tgp_fixed`. Without it, a gain of `tgp_fixed` over `random` could come from milder weights alone |

| Main comparison, intervals over the 6 targets | Prediction |
|---|---|
| 1. narrow: `tgp_unseen` - `random` | above 0 |
| 2. narrow: `tgp_fixed` - `random` | above 0 |
| 3. narrow: `tgp_unseen` - `all_plus_judges` | not above 0 |
| 4. broad: `tgp_fixed` - `random` | includes 0 |

If 1 or 2 holds, also read `tgp_unseen` - `source_only` and `tgp_fixed` - `random_soft`. If 3 holds, simply training on the judge data is at least as good, and we say so in the same sentence.
Every row is reported. No setting changes after seeing results.

### Additions to step 2 (26 December, 14:20)

**Order of events, stated openly:** the 480 runs of step 2 had already been started when these additions arrived. They were written and committed **before any step 2 result was opened**. They change no run, only how the runs are read.

**One extra planned comparison:** narrow, `tgp_unseen` - `source_only` (= "all").

**Claim rules**, narrow setting, 95% intervals over the 6 targets. "Beats" = the interval lies above 0. "Nothing" = none of the three TGP versions.

| Outcome | Claim |
|---|---|
| `tgp_unseen` beats `random` and `source_only`, not `all_plus_judges` | "weighting passes on useful information from unseen judges; we found no advantage over training on the judge pairs". Training is called better only if that interval excludes 0 |
| `tgp_unseen` beats `random`, not `source_only` | "better than random weights, no gain over plain training" |
| nothing beats `random`, but `all_plus_judges` beats `source_only` | "the judge data was useful, but weighting could not deliver it" |
| nothing beats `random` or `source_only` | "uninformative" |
| `tgp_fixed` beats `random`, not `random_soft` | "milder weights explain the gain, not the judge" |
| any other outcome | report the numbers and ask |

## Why does TGP fall below random on broad Reddit? (finished Job C runs)

Fixed on 26 December before the replay. The source-validation accuracies were already saved in the Job C files, and one of the 30 files had been opened.

**Hypothesis:** TGP keeps favouring the same items, so it moves away from plain training and overfits the judge, while random weights average out. `tgp_unseen_8` against `random`, paired, seeds averaged, intervals over the 6 targets:

| Measure | Prediction for TGP |
|---|---|
| 1. source-validation accuracy (saved) | lower |
| 2. logistic loss on the judge pairs of `tgp_unseen_8` | lower |
| 3. distance of the final weights from the `all` model, divided by the length of the `all` weights | larger |

Replay: only `tgp_unseen_8`, `random`, `all`, same seeds, data and saved learning rates. Used only if every replayed accuracy is within 0.1 points of the saved one. **Rule:** if 1 is not lower, the hypothesis failed. All three as predicted: consistent. Otherwise: partly.
Secondary: 1 - cosine to the `all` weights (3 without the effect of length), and the judge loss on pairs of the same judge subreddits that TGP did **not** use (shows overfitting).

## Commands
```bash
python -m headroom.gap gap --data ../ATML-dec26/data/shp14.pt --hh_cache ../ATML_project/headroom/cache
python -m headroom.gap summary
```

## Results of step 1 (560 tuned runs, RTX 4060; [summary](docs/results/gap/summary_step1.txt), [all runs](docs/results/gap/runs_step1.csv))

| Main gap: `source_plus_target` - `source_only` | Narrow (1 subreddit) | Broad (5 subreddits) |
|---|---|---|
| **score ratio >= 2** | **+2.87 [+1.82, +3.92]** | +0.68 [-0.19, +1.56] |
| all score ratios (secondary) | +2.84 [+1.81, +3.87] | +0.81 [+0.21, +1.41] |

- **By the rule, step 2 can run on Reddit:** the narrow gap is above 1.5 points and its interval excludes 0. It is positive for all 6 targets (+2.1 to +4.8).
- **Broad training leaves little to gain**, also when half of each batch is target data (+1.07 [-0.48, +2.63]) or only target data is used (+0.26 [-1.47, +1.99]).
- **Near-tied votes do not explain the small gap.** The gaps are about the same with and without the ratio filter.
- Limit: part of the narrow gap may come from simply having more and more varied data, not from the target itself. In step 2, `all_plus_judges` shows how much.

| HH-RLHF | Source only | Main gap |
|---|---|---|
| helpful to harmless (interval over 5 seeds) | 38.4% | +11.84 [+6.05, +17.64] |
| harmless to helpful (interval over 3 targets) | 41.7% | +11.99 [+0.23, +23.76] |

The HH gaps are large because the source model is **below 50%**: the two kinds of preference partly contradict each other. That is a conflict, not missing knowledge, and we have no unseen domains there to serve as judges.
3 of the 80 HH runs stayed at the edge of the learning-rate grid.

## Results of step 2 (480 tuned runs; [summary](docs/results/gap/summary_step2.txt), [all runs](docs/results/gap/runs_step2.csv))

| Main comparison | Result | Prediction |
|---|---|---|
| 1. narrow: `tgp_unseen` - `random` | +1.01 [-0.53, +2.54] | failed |
| 2. narrow: `tgp_fixed` - `random` | **+0.99 [+0.42, +1.56]** | held |
| 3. narrow: `tgp_unseen` - `all_plus_judges` | -0.74 [-1.76, +0.28] | held |
| 4. broad: `tgp_fixed` - `random` | -0.39 [-1.18, +0.40] | held |
| 5. narrow: `tgp_unseen` - `source_only` | +0.64 [-0.43, +1.72] | none made |

**Claim by the fixed rules:** `tgp_fixed` beats `random` (all 6 targets) but not `random_soft` (+0.55 [-0.17, +1.27]), so we do not credit the judge: "milder weights explain the gain, not the judge".
The interval for that comparison is wide, and `random_soft` does not clearly beat `random` either (+0.45 [-0.51, +1.40]). So the data do not separate the two explanations; the rule decides what we may claim.

Also: training on the judge pairs beats `tgp_fixed` in all 6 targets (+0.75 [+0.42, +1.08]) and plain training (+1.38 [+0.66, +2.10]). In the broad setting the correction removes most of the harm (`tgp_fixed` - `tgp_unseen` +0.94 [+0.26, +1.63]).

## Results of the replay ([output](docs/results/gap/why.txt), [runs](docs/results/gap/why_runs.csv))

All 90 replayed runs give exactly the saved accuracy. TGP with 8 unseen judges minus random weights, broad setting:

| Measure | Result | Prediction |
|---|---|---|
| Source-validation accuracy | -1.99 [-2.22, -1.77] | held |
| Loss on the judge pairs it used | -0.026 [-0.042, -0.011] | held |
| Distance from the plainly trained model | +0.70 [+0.35, +1.05] (1.04 against 0.34) | held |
| Secondary: loss on **other** pairs of the same judge subreddits | **+0.014 [+0.010, +0.017]** | - |

TGP fits the judge pairs it sees better and other pairs from the same subreddits worse: it overfits its judge. This is consistent with the hypothesis. It does not prove that this causes the lower target accuracy, and we did not test
directly whether TGP keeps favouring the same items.
