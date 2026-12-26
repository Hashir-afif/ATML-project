# Lambda 30 and 100 on PACS

**Status:** fixed on 26 December 2026, before any of these runs. **Added because the share was still rising at lambda 10** (Job B), so it is a follow-up to a seen result.

PACS, weighted examples, frozen features, judge = the whole labelled target half, seeds 0-4, all targets, lambda 30 and 100: `perfect`, `random`, `direct`. 120 runs, same code, settings and GPU (RTX 4060 Laptop) as Job B.

- **Main:** share = (perfect - random) / (direct - random), all three at the same lambda, paired by seed.
- Job B had `direct` only at lambda 1. To compare with lambda 3 and 10, the share with `direct` at lambda 1 is reported for all four lambdas. "Rising" is judged on this series.
- Mean share above one third under either definition: remove "less than a third" everywhere.
- Mean share at lambda 100 not above the highest at 3, 10 and 30: no longer rising; give the highest share seen, for this setup only.
- Lambda is not chosen from these results. The runs use target labels and are analysis only.
