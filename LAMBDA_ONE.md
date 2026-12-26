# Does TGP help when the pair loss is strong and the network is fine-tuned?

**Status:** Completed. All 64 new runs and 96 historical baselines passed verification. The original plan below was proposed on 26 December 2026, before training, on `lambda-one` from `empirical-study` at `a732ca9`.

## Results

At λ = 1, TGP averaged **81.64%** target accuracy across eight seeds and four PACS styles, compared with **81.84%** for shuffled TGP. The paired difference was **−0.20 percentage points** (95% CI −0.73 to +0.34). The estimate went in the predicted direction in both seed groups. The interval allows for a small gain or a larger loss, so the experiment establishes neither superiority nor equivalence.

Increasing λ from 0.1 to 1 changed the TGP advantage over shuffling by −0.27 points (exploratory 95% CI −1.27 to +0.73). This gives no clear evidence that a stronger pair loss makes weight assignment more beneficial. TGP at λ = 1 also showed no clear gain over ERM (−0.10 points, 95% CI −1.02 to +0.81). Historical training environments may differ. The source-selected λ = 0.1 remains the primary benchmark.

See the [full summary](docs/results/fixes/lambda_one_summary.txt) for the domain scores, seed differences, timing, losses and source revisions. Shards 0–3 used `73d16e8` and shard 4 used `3fd381b`. Only the shard status table in this document changed between them. The verifier accepts this specific pair of revisions and requires matching PyTorch, CUDA and image cache hashes across shards.

## Why

On PACS, full fine-tuning at λ = 0.1 gave TGP a lead of 0.02 percentage points over ERM and a difference of −0.35 points against shuffled TGP on five confirmation seeds. Both intervals included zero. Would the assignment of weights matter more if the pair loss had ten times the coefficient?

| PACS comparison | Frozen ResNet-18 | Full fine-tuning |
|---|---|---|
| TGP vs shuffled, source-selected λ | 0.03, no clear gain | 0.1, no clear gain on confirmation seeds |
| TGP vs shuffled, λ = 1 | Completed | **This experiment** |

The [fine-tuned oracle test](https://github.com/Hashir-afif/ATML-project/blob/a732ca95f4427ec2e8c2463a2231842d000eb35b/docs/results/fixes/ft_oracle_summary.txt) compared target-guided and random weights on half the target. Its estimate was −0.76 points [−4.62, +3.09]. Here the judge sees source labels only and evaluation uses the entire held-out style. Pair gradients update the backbone even though the utility calculation uses only the adapter. The frozen experiment leaves this case open.

## The experiment

| Method | Seeds 0–2 | Seeds 3–7 |
|---|---|---|
| ERM | Reuse 12 | Reuse 20 |
| TGP and TGP-shuffled, λ = 0.1 | Reuse 24 | Reuse 40 |
| TGP and TGP-shuffled, λ = 1 | **Run 24** | **Run 40** |

Train two methods × four held-out styles × eight seeds = **64 new runs**. Reuse 96 historical results. The earlier outcomes are known. Treat this as a follow-up with matched seeds and report both seed groups alongside the pooled estimate.

- **Data.** Use the same PACS images, source splits, augmentation and domain rotation as [confirm](https://github.com/Hashir-afif/ATML-project/blob/a732ca95f4427ec2e8c2463a2231842d000eb35b/EMPIRICAL_STUDY.md). Hold out art painting, cartoon, photo and sketch in turn. Use the full target for evaluation only.
- **Training.** Copy the corrected `confirm` settings in [run_fixes.py](https://github.com/Hashir-afif/ATML-project/blob/a732ca95f4427ec2e8c2463a2231842d000eb35b/scripts/run_fixes.py). Use ImageNet ResNet-18, full fine-tuning, frozen BatchNorm, AMP, 5,000 steps, 32 images per source, AdamW, backbone LR 0.00005, head LR 0.001, weight decay 0.0001, cosine schedule and EMA decay 0.999.
- **Pairs.** Use up to 64 hard cross-domain same-class pairs, temperature 0.1, negative-only denominator plus the designated positive, held-out source probe fraction 0.2, probe size 128, fixed sampling, floor 0, clip 3 and scoring every step. Disable gating, corruption and oracle access. Set λ = 1 for both methods. Shuffled TGP permutes its own computed weights within each step. The models can select different hard pairs as their representations diverge.
- **Selection.** Evaluate every 500 steps. Use the ordinary checkpoint with highest source validation accuracy, taking the earliest tie. Keep final and EMA scores as diagnostics. Report all runs. λ = 1 is fixed for this sensitivity test, and the original source-selected result stays the primary benchmark.

## Predictions and comparisons, fixed before training

**Prediction.** At λ = 1, mean target accuracy for TGP will be at or below that of shuffled TGP. A weak source judge could even hurt when its decisions carry more weight.

**Primary comparison.** For each seed, subtract shuffled accuracy from TGP accuracy at λ = 1 within each target, then average those four differences. Report the mean and two-sided 95% paired t interval across eight seed means (7 degrees of freedom), in percentage points. Show the four domain means and all eight seed differences. The 32 domain-seed differences share seeds.

**Secondary comparisons.** Apply the same calculation to each of the following. Label intervals exploratory.

1. TGP at λ = 1 minus ERM, for practical benefit.
2. TGP at λ = 1 minus TGP at λ = 0.1, and the corresponding change for shuffled TGP.
3. The change in the benefit of assigning weights, (TGP − shuffled) at 1 minus (TGP − shuffled) at 0.1. Use the paired difference directly to assess whether the gap changes with λ.

| Result | Interpretation |
|---|---|
| Primary interval entirely above zero | The learned assignment helps relative to shuffling at λ = 1. Check ERM separately before claiming practical benefit. |
| Primary interval entirely below zero | Shuffling does better at λ = 1. |
| Primary interval includes zero | Report the range of plausible gains and harms. Equivalence remains unresolved. |
| Both methods move similarly when λ increases | Look at the interaction interval to judge how precisely the change in the assignment benefit was measured. |

A larger coefficient need not yield a tenfold increase in the actual gradient. A null effect alone cannot distinguish a weak judge from limited room for improvement. Report mean training time per step, scoring time, and classification and contrastive losses alongside accuracy.

## Checks before running

1. Read the five canonical `fixes_finetune_shard_<N>.zip` and five `confirm_shard_<N>.zip` files from `docs/results/fixes/`. Exclude additional reruns and gated variants. Require exactly one ERM, TGP and TGP-shuffled record for every seed and target. Reproduce the published [three-seed](https://github.com/Hashir-afif/ATML-project/blob/a732ca95f4427ec2e8c2463a2231842d000eb35b/docs/results/fixes/finetune_corrected_summary.txt) and [five-seed](https://github.com/Hashir-afif/ATML-project/blob/a732ca95f4427ec2e8c2463a2231842d000eb35b/docs/results/fixes/confirm_summary.txt) means.
2. Compare the training settings with each matched baseline. Account for the earlier model-saving flag and defaults added later. Check hardware and software provenance where available. Report any uncertainty about the historical environment with the cross-run comparisons.
3. Run the existing tests. Dry-run all five lists and verify 64 unique jobs and 32 complete pairs. Smoke-test both methods on one seed and target for finite losses and weights, matched source batches and correct weight permutation. Keep smoke outputs outside the sweep.

## How to run your shard

Use five Kaggle T4 ×2 jobs. Number the 32 seed-target combinations from zero in seed-major order, following the domain order above. Assign combination k to shard k modulo 5. Each GPU runs one method for the same combination. Alternate which GPU runs TGP on successive combinations within a shard.

| Shard | Matched pairs | Runs | Person | Status |
|---|---:|---:|---|---|
| 0 | 7 | 14 | Hyder | Completed |
| 1 | 7 | 14 | Hyder | Completed |
| 2 | 6 | 12 | Hyder | Completed |
| 3 | 6 | 12 | Hyder | Completed |
| 4 | 6 | 12 | Haseeb Ullah Khan | Completed |

At the historical median of 236–246 ms per step, allow about 21–22 single-GPU hours of training overall, or roughly 2–2.5 hours per dual-T4 shard before setup and evaluation. Run the following from a Git checkout of `lambda-one`. On Kaggle select GPU T4 x2, enable Internet and use a private checkout as in the [confirmation guide](EMPIRICAL_STUDY.md). Use the same commit on all five jobs. Change 0 to the assigned shard number.

```bash
python -m pip install -q -r requirements.txt
python scripts/lambda_one.py --dry
python kaggle/run_lambda_one.py --shard 0
```

The launcher checks the tests, prepares PACS images if needed, and smoke-tests the matched batches and actual weight permutations before starting both workers. It saves the ZIP and per-GPU logs under `/kaggle/working`. Resume by running the same command with the same output directory. Verified runs are reused. The default local output directory is `results/lambda_one_shards/`.

## After all shards are in

Return `lambda_one_shard_<N>.zip` to `docs/results/fixes/`. Include each run's result.json and diag.npz plus the source commit, environment, device names and run list. Record failed attempts and retry the same configuration. Verify all 10 evaluation checkpoints per run, finite metrics, source checkpoint selection, configuration, unique coverage and archive integrity before merging.

Write `docs/results/fixes/lambda_one_summary.txt` with all planned comparisons and both seed groups. If any jobs are missing, report the missing combinations and defer the eight-seed conclusion until all 64 pass.

After collecting all five ZIPs, run the verifier from the repository root.

```bash
python scripts/lambda_one.py
```

The verifier reads the archives directly and writes the summary once the complete grid passes. Use `--folder PATH` to check new archives in another directory. Historical references always come from the canonical repository ZIPs.
