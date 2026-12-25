# Does the oracle need correct pairs?

**Status:** complete. All five shards passed verification (160 runs). See the [results summary](docs/results/fixes/pair_content_summary.md). The plan was drafted on 25 December 2026 from `empirical-study` at `15f49af`.

## Why

On frozen PACS at lambda 1, weights guided by labelled target images beat random weights by 3.23 percentage points
[95% interval +1.63, +4.83]. That comparison used same-class pairs. We want to know how much of the gain
survives if the contrastive loss is given deliberately wrong-class pairs.

The pair determines the update proposed by the contrastive loss. The judge determines how much that update counts.
Replacing the partner changes the proposed update while keeping the judge's labels and scoring rule fixed.

## The experiment

| Weights | Correct pairs | Wrong-class pairs |
|---|---|---|
| `perfect` | `perfect_correct` | `perfect_wrong` |
| `noise` | `noise_correct` | `noise_wrong` |

- **Data and model.** Use the original `data/pacs_resnet18_feats.pt` cache and record its SHA-256. Use a frozen ResNet-18,
  the corrected PACS settings from the lambda sweep, lambda 1, and 3,000 steps. Run seeds 20–29 across all four held-out
  styles. Four conditions × ten seeds × four styles gives **160 runs**.
- **Pairs.** Start from the existing hard cross-domain same-class candidates, up to 64 per step. For the wrong-class
  conditions, replace each eligible partner using `--corrupt 1.0` and apply the contrastive loss to the resulting pairs.
  Keep the source labels used for ordinary classification intact. Use matched seeds and the same sampling and replacement
  rules in both weighting conditions.
- **Contrastive denominator.** Include the selected partner once alongside the eligible negatives in all four conditions,
  both for utility scoring and for training. A wrong-class partner would otherwise also appear among the negatives in the
  existing denominator.
- **Judge and evaluation.** Use the existing half-target split. `perfect` uses the labelled judge half to score pairs
  (`--oracle_mix 1`). `noise` uses random scores with the same weight transformation (`--oracle_mix 0`).
  Evaluate all four conditions on the same other half. Choose checkpoints by source validation accuracy.

## Predictions and comparisons, fixed before the sweep

**Prediction.** The oracle's gain over random weights will be smaller with wrong-class pairs.

**Main comparison.** Calculate `(perfect_correct - noise_correct) - (perfect_wrong - noise_wrong)` in percentage points.
Average the four held-out styles within each seed and report the paired mean and 95% t interval over the ten seed-level
differences. Report the four cells, the two oracle-over-random gains and their intervals, and the results for each style.

| Result | Interpretation |
|---|---|
| The interaction interval is above zero | Correct class pairing contributes to the oracle's advantage over random weights in this setup. |
| The wrong-pair gain interval is above zero and the interaction interval is entirely within ±1 percentage point | The oracle's advantage survives wrong-class pairing within the pre-specified tolerance. |
| The interaction interval is below zero | The oracle's advantage over random weights is larger with wrong pairs. Check the absolute accuracies before interpreting why. |
| The correct-pair gain is uncertain on the new seeds | The original gain remains unconfirmed in this sweep. Report the interval. |

Correct partners come from hard-pair mining. Replacements are sampled randomly from eligible wrong-class images.
The interaction therefore measures the effect of this replacement procedure, including changes in difficulty and
partner reuse. A surviving gain alone cannot establish target-label leakage or show that pair content is irrelevant.
Mean wrong-pair weight is a normalization check because every pair in the wrong-class cells is wrong and the
weights have mean one. Use the diagnostic weight distribution to examine how the oracle allocates that weight.

The tolerance is a practical threshold for this study. Other outcomes, including a wide interaction interval, are
reported as inconclusive about the size of the difference. A gain over random weights on wrong pairs could reflect
the oracle downweighting harmful updates. A matched ERM reference would address that question in a separately specified
40-run extension.

## Checks before running

1. Confirm that the cache is the one used for the PACS lambda sweep and verify the 160 distinct configurations.
2. Smoke-test all four conditions on the same seed and target. Check finite losses and weights, the judge/evaluation
   split, and that the contrastive loss receives the intended pairs. Exclude smoke-test outputs from the sweep.
3. Log candidate counts, actual wrong-class fractions and weights assigned to wrong pairs. The existing helper can
   leave a pair intact when no eligible wrong-class replacement is available. The audit stops on any mismatch between
   intended and observed pair labels, during the smoke test and the sweep. Resolve any smoke-test discrepancy before
   committing the run plan.
4. Commit the plan and run list before starting the sweep. Record the code commit, feature checksum, hardware, and any
   failures with the results.

## How to run your shard

Each shard has two complete seeds, four held-out styles, and four conditions per seed. That is **32 runs per shard**.

| Shard | Seeds | Person | Status |
|---|---|---|---|
| 0 | 20, 25 | Hyder | Complete |
| 1 | 21, 26 | Hyder | Complete |
| 2 | 22, 27 | Hyder | Complete |
| 3 | 23, 28 | Hyder | Complete |
| 4 | 24, 29 | Hyder | Complete |

Use a Git checkout of `pair-content`, install `requirements.txt`, and supply the original feature file and the SHA-256
confirmed by the owner of the lambda-sweep cache. Set `PACS_FEATURES` to the file path and `PACS_FEATURE_SHA256` to that hash.
Use the same cache and GPU type across shards. On Kaggle, attach the cache as a private input and use `--out /kaggle/working`.
The launcher runs one worker per visible GPU and resumes incomplete shards with a matching manifest.
It refuses to replace a completed ZIP. Use a fresh output directory for a separate rerun.

Run the smoke test once, then replace `0` with your shard number in the dry run and launch commands.

```bash
python scripts/pair_content.py smoke --features "$PACS_FEATURES" --feature-sha256 "$PACS_FEATURE_SHA256"
python scripts/run_fixes.py pair_content --shard 0/5 --dry
python scripts/pair_content.py run --shard 0 --features "$PACS_FEATURES" --feature-sha256 "$PACS_FEATURE_SHA256"
```

When the log says `COMPLETE`, return `pair_content_shard_<N>.zip` to `docs/results/fixes/`.
The archive includes the per-run results and diagnostics, plus the cache checksum, code commit, and hardware used.

## After all shards are in

Supply all five ZIPs together for final verification. The merge command checks the source commit, device type and
feature checksum across the supplied shards. Each ZIP must contain 32 result files, 32 diagnostic files and a manifest.
The verifier checks checkpoint summaries against history and sampled diagnostic rows against per-step pair counts.
It extracts the results under `results/fixes/pair_content/` and prints the planned
comparisons when all five shards are available.

```bash
python scripts/pair_content.py merge --feature-sha256 "$PACS_FEATURE_SHA256" docs/results/fixes/pair_content_shard_*.zip
```
