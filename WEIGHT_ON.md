# Pairs or examples: what does a judge have to weight before a perfect judge helps?

**Status:** planned on 25 December 2026, before any of these runs. PACS runs on Hashir's laptop, Office-Home on one Kaggle account. **Nobody else needs
to run it.**

## Why

A judge with the target's labels ("perfect") should be the best possible judge. With image *pairs* it helped on PACS and did nothing on Office-Home. On
text preferences, where single *examples* are weighted, it helped a lot under label noise. So is it pairs against examples, or just the datasets?

**The idea.** Weights can only combine the gradients of the items in the batch. So a weighted step can never line up with the judge's gradient better than the
part of that gradient which the items can reach. We call that part the **reach**:

    reach = |projection of the judge gradient c onto the span of the item gradients| / |c|        cosine(weighted gradient, c) <= reach

In a quick check on synthetic features, pairs reached a cosine of 0.02-0.10 and single examples 0.25-0.50.

## The experiment

Only what is weighted changes. Same images, judge, usefulness rule (adapter gradients) and weight rule (floor 0, clip 3).

| `--weight_on` | Extra loss (lambda 1), added to ordinary cross-entropy |
|---|---|
| `pairs` | weighted contrastive loss of the 64 hardest pairs from the two pair domains |
| `examples` | weighted cross-entropy of the 64 images of the same two domains |

| Judge | PACS | Office-Home |
|---|---|---|
| `perfect` | the whole labelled target half | 128 labelled target images of the batch's 8 classes |
| `perfect_alt` (the other size) | 128 random labelled target images | the whole labelled target half |
| `tgp` | 128 reserved source images | the same, from the batch's classes |
| `noise` | random weights | random weights |

Frozen ResNet-18, lambda 1, seeds 0-4, all 4 targets: 160 runs per dataset. `perfect` and `perfect_alt` use target labels: they explain the method and are not
competing methods. Cosine and reach are logged at steps 100, 500, 1000, 2000 and 2900, each averaged over 12 steps.

## Predictions, fixed in advance

1. A perfect judge helps much more when it weights examples than pairs, on both datasets.
   **Main comparison:** (perfect - noise) for examples minus (perfect - noise) for pairs, per dataset, 95% interval over seeds.
2. A source judge (`tgp`) gives no real gain either way, because plain training already uses that data.
3. Settings with a higher cosine at step 100 show a larger gain of the perfect judge. One plot with every setting, including the Reddit preference data.

We report everything, whatever comes out. If 1 fails, the pairs explanation is wrong. For 3, the settings share data and seeds, so the plot is
descriptive: we do not claim a significance level.

## Commands

```bash
python scripts/run_weight_on.py run --dataset pacs              # needs the original data/pacs_resnet18_feats.pt
python scripts/run_weight_on.py summary --dataset pacs
python kaggle/run_officehome.py --weight_on                     # Office-Home on Kaggle: features, tests, runs, table, zip
```
