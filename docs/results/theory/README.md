# PACS theory tests

The gradient-size effect appeared, but these runs do not establish that it hurts accuracy.

## Test A

Frozen ResNet-18, lambda 1, seeds 10 through 14, four held-out domains, 3,000 steps. The [full results](run_theory.txt) use half of each target domain for evaluation. Keep them separate from the full-domain fine-tuning results.

TGP averaged 65.24% against 65.85% for random weights. The paired difference was -0.61 percentage points (95% t interval across five seed means, -1.46 to +0.25). The direction matches the earlier finding, but these fresh seeds do not confirm a reliable deficit. All six planned intervals include zero.

Over the final 500 steps, the weighted mean gradient norm divided by the unweighted mean was 1.22 for TGP, 1.29 for the noise judge and 1.03 for random weights. Normalization reduced the first two ratios to 0.99 each. Normalized TGP averaged 65.04%, a change of -0.20 points relative to TGP (95% interval -1.23 to +0.83). Removing the preference for large gradients had no demonstrated accuracy benefit.

## Test B

Across four targets and three seeds, mean ERM cancellation ratio fell from 0.818 at step 100 to 0.653 at step 3,000. A lower ratio indicates stronger cancellation. At step 3,000 the pooled gradient norm was smaller than the judge gap in all 12 target-seed combinations for each mixed setting.

Agreement with ERM at the final checkpoint was 93.4% at lambda 0.03, 91.5% for a second ERM seed and 87.3% at lambda 1. This supports the weak-weight prediction descriptively. The strong-weight model diverged more than the second ERM seed. See the [table](theory_checks.txt) and [240 measurements](checks.csv).

## Run details

[Private Kaggle notebook](https://www.kaggle.com/code/mbh2006/atml-pacs-theory-test), version 1. Source commit 5c8e7d3. PyTorch 2.11.0+cu130, two Tesla T4 GPUs, 70 Test A runs each. All 12 tests passed with 18 deprecation warnings. No CPU runs were included. The original cache was used without rebuilding or extracting it.

Feature SHA-256 `873154e352867f8cb3576b6b63d2855a6aae7e4bf233337e1f6bcac81dfb00c2`

Verified all 140 distinct method, target and seed combinations and their source-selected checkpoints. Recomputed all six planned paired comparisons and verified Test B coverage and finite measurements.
