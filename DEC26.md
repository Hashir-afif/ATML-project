# Experiments of 26 December: class mix, stronger weights, more judge domains

**Status:** fixed on 25 December 2026, before any of these runs. A teammate runs them on Kaggle ([KAGGLE_RUN_ME.md](KAGGLE_RUN_ME.md)). Nobody changes settings, variants
or seeds after seeing results, and every row is reported. Everything that uses target labels (`perfect`, `class_only`, `within_class`, `class_prior`, `erm_prior`,
`direct`, the agreement in Job C) is **analysis only**, never a competing method. Checkpoints and learning rates are chosen on source data only.

Runs are compared only with runs on the same type of GPU, so the baselines are repeated.

## The free check before Job A (finished runs, no training)

**Hypothesis:** on PACS, a perfect judge helps mainly because it reveals which classes are common in the target. In Sketch, houses are 2% of the images and people
4%, against 12-26% in the other styles.

- Sketch has the largest gain of perfect over random weights: +6.49 [+2.82, +10.17] for pairs and +6.97 [+2.73, +11.21] for examples. So Job A goes ahead.
- The class weights only partly follow the class mix: Spearman correlation with target frequency / source frequency is +0.61, +0.50, -0.04, +0.39 for pairs (Art, Cartoon, Photo, Sketch) and
  +0.57, +0.29, -0.07, +0.39 for examples. With 7 classes, none is significant.
- **Expectation written down now:** `class_only` helps, `class_prior` helps less or not at all. This is a guess and changes nothing in the rules below.

## Job A: is it the class mix? (PACS, 240 runs)

Frozen features, lambda 1, seeds 0-4, 4 targets, judge = the whole labelled target half, for weighted pairs and for weighted examples.

| Weights | Meaning |
|---|---|
| `perfect`, `random` | as before |
| `class_only` | the mean perfect weight of the item's class in that batch |
| `within_class` | perfect weight / mean of its class in that batch, so every class averages 1 (1 if the class mean is 0). The limit of 3 applies before the weights are rescaled to mean 1, so single weights can be larger, for `perfect` too; the largest is reported |
| `class_prior` | no judge: class frequency in the labelled target half / mean frequency in the three sources' training images, rescaled to mean 1 in the batch |

Plus `erm` and `erm_prior` (plain cross-entropy, each image weighted with its `class_prior`).

Main comparisons, 95% intervals over seeds, judged on ordinary accuracy: **1** `class_only - random`, **2** `perfect - within_class`, **3** `class_prior - random`. Class-balanced accuracy and
every target are reported next to it.

| Result | Meaning |
|---|---|
| 1 and 2 above 0 | Supported: much of what the judge adds is about classes |
| 3 above 0 as well | Stronger: knowing the class mix alone is enough to gain |
| 1 includes 0, and `within_class - random` is above 0 | Not supported: the judge picks useful items within a class |
| Anything else | Unclear |

`class_only` still comes from the judge, so it can carry more than the class mix. Only `class_prior` tests the class mix by itself.

## Job B: does stronger weighting recover more? (PACS and Office-Home, 200 runs)

Weighted examples, whole-half judge, seeds 0-4, all targets, each dataset's own sampler: `perfect` and `random` at lambda 3 and 10, and `direct` (training on the labelled target half, lambda 1).

**Main result:** share recovered = (perfect - random) / (direct - random at the same lambda), per lambda and dataset, paired by seed.
- All shares below one third: the main claim holds for stronger weighting too.
- Any share above one third: the claim must say "at lambda 1", and we report that stronger weighting recovers more.

## Job C: do more judge domains help? (Reddit SHP, linear model, 330 tuned runs)

A judge should be a domain the model never trains on, and several should be better than one. Each of the 6 pilot subreddits is held out in turn; training on the other 5, clean labels, 5 seeds.
Judges: the 8 subreddits with the most training pairs among the other 12 (legaladvice, explainlikeimfive, askscience, askphilosophy, askhr, askphysics, askdocs, askanthropology).

| Method | What it does |
|---|---|
| `tgp_unseen_K` | TGP; judge = N pairs from K = 1, 2, 4, 8 unseen subreddits |
| `tgp_trained` | TGP; judge = N reserved pairs of the training subreddits |
| `random`, `all` | random weights; plain training |
| `all_plus_K` | plain training on the same pairs plus the N judge pairs of `tgp_unseen_K` |

Choices the plan left open, made before any run:
- **N = 2,008.** At most 5 pairs per post, as in the pilot, leaves 2,013 pairs in the smallest judge subreddit (askdocs); 2,008 divides by 8.
- **The same training pairs for every method:** the sources without the fifth of prompts reserved for `tgp_trained`.
- **The whole judge set is used at every step**, and its subreddits count equally.
- **`all_plus_K`: every pair is equally likely**, so the judge pairs are about 6% of a batch.
- **Agreement:** Spearman correlation in the batch between the judge's scores and the usefulness for the labelled target half, mean of 5 checkpoints (steps 50, 250, 500, 1000, 1450; 12 steps each).
- The judge features were extracted on the same laptop, with the same model and settings as the pilot's, so the notebooks need no internet.

Main comparisons, 95% intervals over the 6 targets: **1** agreement at K = 8 minus K = 1; **2** accuracy of `tgp_unseen_8 - random`; **3** accuracy of `tgp_unseen_8 - all_plus_8`. If 2 is above 0 but 3 is
not, the judge works, but training on the extra subreddits is at least as good, and we report it that way.

## Commands
```bash
python scripts/run_dec26.py run --job A --features_dir data          # or B; add --shard 0/2 per GPU
python -m headroom.more_judges prepare --out data                    # once, needs the SHP cache
python -m headroom.more_judges run --data data/shp14.pt --out results/dec26/C
python kaggle/make_dec26_package.py --features data ../ATML_project/data --to ../ATML-dec26-package
```
