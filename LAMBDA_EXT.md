# Lambda 30 and 100 on PACS

**Status:** done, results below. Fixed on 26 December 2026, before any of these runs (commit 31ac8d3). **Added because the share was still rising at lambda 10** (Job B), so it is a follow-up to a seen result.

PACS, weighted examples, frozen features, judge = the whole labelled target half, seeds 0-4, all targets, lambda 30 and 100: `perfect`, `random`, `direct`. 120 runs, same code, settings and GPU (RTX 4060 Laptop) as Job B.

- **Main:** share = (perfect - random) / (direct - random), all three at the same lambda, paired by seed.
- Job B had `direct` only at lambda 1. To compare with lambda 3 and 10, the share with `direct` at lambda 1 is reported for all four lambdas. "Rising" is judged on this series.
- Mean share above one third under either definition: remove "less than a third" everywhere.
- Mean share at lambda 100 not above the highest at 3, 10 and 30: no longer rising; give the highest share seen, for this setup only.
- Lambda is not chosen from these results. The runs use target labels and are analysis only.

## Results (120 of 120 runs; [summary](docs/results/lambda_ext/summary.txt), [runs](docs/results/lambda_ext/runs.csv))

| lambda | perfect - random | Share, direct at the same lambda (main) | Share, direct at lambda 1 |
|---|---|---|---|
| 10 (Job B) | +6.41 [+5.46, +7.36] | - | 28% [24, 32] |
| 30 | +5.90 [+3.62, +8.18] | 26% [16, 35] | 26% [16, 36] |
| 100 | +6.47 [+4.45, +8.48] | 28% [20, 35] | 29% [21, 36] |

- **No average share is above one third.** But the intervals at lambda 30 and 100 include one third, so "less than a third" is not used as a firm claim any more.
- **Rising?** Our rule compares averages and says "still rising", by 0.2 percentage points (28.5% against 28.3%). That is far inside the noise: the difference between lambda 100 and 10 is 0 points [-7, +7]. We write "no clear rise after
  lambda 10" and state the rule's literal outcome here.
