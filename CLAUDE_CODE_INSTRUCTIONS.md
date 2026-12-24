# TGP project: instructions for Claude Code

You are working in the TGP repository (Transfer-Guided Hard Positives, domain generalization on PACS).
Install the code in `tgp_fixes.zip`, check it, run the experiments below in order, and update the write-up.
**The deadline is 28 December 2026. Start no new experiments after the night of 26 December.**

## 1. Why this work is needed

A code review found these problems in the current pipeline:

| # | Problem | Where | Fix |
|---|---|---|---|
| 1 | The probe uses images the model also trains on, so it is not held out | `train.py`, `oracle_study.py` | `--probe_holdout 0.2` |
| 2 | The SupCon denominator contains same-class images that are never positives, so the loss pushes same-class images apart | `losses.py`, `log_prob_matrix` | `--denominator neg` |
| 3 | Probe draws and weight shuffles use the batch generator, so methods see different batches | `train.py` | `--fix_sampling` |
| 4 | The same-domain probe never uses the last source domain, because `roles()` always puts the lower index in A | `data.py`, `roles` | `--fix_sampling` |
| 5 | Weights are rescaled after clipping. With floor 0 the clip does not bound them: one positive pair out of 64 gets weight 64 | `losses.py`, `bounded_weights` | `--gate` |
| 6 | If no pair has positive utility, TGP falls back to full uniform alignment | `losses.py`, `bounded_weights` | `--gate` |

All fixes are off by default. In CPU tests on synthetic data, the default code matched the old code exactly.
It has not been run on the real PACS data or on a GPU.

## 2. Rules

1. **Never use target accuracy to choose anything**: no hyperparameter, variant, checkpoint or seed. Use source
   validation. The `oracle` method and the two oracle scripts use target labels for analysis only. Never list them
   as competing methods.
2. **Never delete or overwrite old results.** New results go to `results/fixes/`, `results/oracle_fixed/` and
   `results/oracle_finetuned/`.
3. **Do not mix old and corrected runs in one table.** Training sets and losses differ.
4. **Report every result, including negative ones.** Do not add variants, seeds or settings because a result is
   disappointing.
5. Do not touch a Kaggle shard that is still running.
6. If a check in section 3 fails, or a result looks impossible, stop and tell the user. Do not work around it.
7. Do not commit or push unless the user asks.

## 3. Install and check

1. Run `git status`. If there are uncommitted changes, tell the user before continuing.
2. Create a branch: `git checkout -b probe-and-loss-fixes`.
3. Extract `tgp_fixes.zip` into the repository root. It replaces `tgp/data.py`, `tgp/images.py`, `tgp/losses.py`,
   `tgp/utility.py`, `tgp/train.py` and `scripts/oracle_study.py`, and adds
   `scripts/unseen_domain_study.py`, `scripts/diagnostics.py`, `scripts/run_fixes.py` and `tests/test_fixes.py`.
4. Read `git diff`. If the repository versions had changes that the zip does not contain, merge them by hand.
5. Run all tests: `python -m pytest tests`
6. Check that defaults still reproduce an old result on the real data. Pick one finished **frozen** TGP run, read
   every setting from the `config` in its `result.json`, and rerun it with a different `--out_dir`.
   `test_at_best_val` must match to two decimal places in percent.

## 4. Frozen experiments

Run in this order. Every `run_fixes.py` stage skips finished runs, so it is safe to stop and restart it.
Times use the 26 s per run measured in the pilot. Methods that score pairs will be slower.

| Step | Command | Runs | Time |
|---|---|---|---|
| A | `python scripts/diagnostics.py --results results` | - | minutes |
| B | `python scripts/unseen_domain_study.py` | 36 | under 1 h |
| C | `python scripts/oracle_study.py --probe_holdout 0.2 --fix_sampling --checkpoints 100 500 1000 1500 2000 3000 --out results/oracle_fixed/all` | 12 | see note |
| D | same as C, plus `--denominator neg --out results/oracle_fixed/neg` | 12 | see note |
| E | `python scripts/run_fixes.py tune` | 192 | 1.4 h |
| F | `python scripts/run_fixes.py oracle` | 160 | 1.1 h |
| G | `python scripts/run_fixes.py core` | 400 | 2.9 h |
| H | `python scripts/run_fixes.py corrupt` | 240 | 1.7 h |
| I | `python scripts/run_fixes.py original` | 120 | 0.9 h |

Note: C and D should take about 1.5 times as long as the original oracle study, which used 4 checkpoints, not 6.

F, G and H need `lambdas.json` from E. **If time is short, drop I first, then H.** Add `--summary` to any stage to
print its tables again.

### What each step answers

- **A, first table:** if `best_step/steps` is small, the selected models come from before the signal fades, so fading
  cannot explain accuracy. A `max w` far above 3 confirms problem 5 in real runs.
- **A, second table:** the share of the push-away force that lands on same-class images. It should be 0. A large
  share confirms problem 2 on real features.
- **B:** is the signal about transfer?
  - `unseen_domain` clearly above `unseen_same`: yes, it is transfer-specific.
  - About equal, or lower: no. The old conclusion holds under a fair test.
  - `unseen_same` above `trained_same` late in training: probing training images was hiding the signal.
- **C and D:** does the signal still fade, and does fixing the loss raise the share of hard pairs that help the target
  (52% before)? Use the "Same pairs, probe from each source domain" table for claims about which probe domain is best.
  The old (target, probe) table changes the pairs and the probe together.
- **F:** can any pair weighting help? Compare `oracle__mix1.0` with `supcon` and `erm`.
  - The perfect signal does not beat `supcon`: pair weighting has no headroom here. This is the main finding.
  - It does: plot accuracy against signal quality (`mix` 0, 0.25, 0.5, 1) and mark where TGP's real signal sits.
  - All rows here are tested on half of the target domain, so never compare them with other tables.
- **G:** the corrected comparison. For TGP's pair choice to matter, `tgp` must beat `tgp_shuffled`, and `tgp_gate`
  must beat `tgp_gate_shuffled`. If both gated versions gain equally, the gain comes from *less* alignment, not from
  *better pairs*.
- **H:** does utility catch wrong-class partners better than distance does (AUROC), and does that protect accuracy?
- **I:** what the denominator fix changed, compared with G. The tuned lambdas differ too, so say so.

## 5. Fine-tuned experiments

1. First finish the old 3-seed comparison and build its table as planned. Label it "original implementation".
2. Compare the settings in the `finetune` stage of `scripts/run_fixes.py` with `scripts/finetune_sweep.py` (steps,
   evaluation interval, learning rates, weight decay, floor, clip). Make the new stage match and tell the user what changed.
3. Run the corrected comparison: 72 runs, about 3.4 h on each of the five Kaggle accounts. On account `i` (0 to 4):

   `python scripts/run_fixes.py finetune --shard i/5`

   Copy each account's `results/fixes/finetune/` into the same local folder, then run
   `python scripts/run_fixes.py finetune --summary`.
   This stage reuses the lambdas already chosen for fine-tuning. State that in the report.
4. Run the oracle study on the fine-tuned model:

   `python scripts/oracle_study.py --backbone resnet18 --probe_holdout 0.2 --fix_sampling --denominator neg --lam 0.25 --seeds 0 --checkpoints 250 1000 2500 5000 --out results/oracle_finetuned`

   Start with `--targets sketch` to measure the time, then run the other targets. With one seed, call it indicative.
5. **Run Office-Home only if steps 1 to 4 are finished by 26 December.** It needs a class-balanced sampler
   (for example 8 classes x 4 images per domain, the same for every method). With 65 classes and 32 random images per
   domain there are only about 16 cross-domain positive pairs per step, so "hardest 64" selects everything.

## 6. Corrections to the write-up

Edit `docs/SUPERVISOR_SUMMARY.md` and add dated entries to `docs/EXPERIMENT_LOG.md`. Keep old entries, and mark any
that are superseded.

- "Held-out source probe" is wrong for the original runs: those images were also in source training.
- "All methods see identical batches" is false for the final TGP, shuffled, same-domain and L2RW runs. This adds noise,
  not bias.
- Source validation picked the worse lambda in **3 of 5** methods, not "all three re-checked". It picked the better one
  for TGP and SupCon-hard.
- In the frozen table TGP is best on Art but not on Photo (L2RW 95.91, TGP 95.89).
- In the pilot, not every contrastive method beat ERM by about 1 point. The same-domain probe gained 0.19.
- The Sketch explanation holds only for the frozen backbone. In fine-tuned seed 0, TGP is second best on Sketch and
  loses to ERM mainly on Art and Cartoon.
- The same-domain comparison was unbalanced (problem 4). Use the results of steps B to D instead.
- "Bounded weights keep training stable" does not hold for the chosen setting, floor 0 (problem 5).
- Write "DomainBed-style", not "the DomainBed protocol": this code uses AdamW, cosine decay and a higher head
  learning rate.
- Add related work: Fish (Shi et al., ICLR 2022, arXiv 2104.09937), DCCL (arXiv 2510.16704), and gradient-based sample
  weighting in contrastive training (arXiv 2407.10104). Read each paper before describing it.

## 7. Report structure

Lead with the question: **when can weighting positive pairs help domain generalization?**

1. Can the signal be measured? (probe size and noise)
2. Does it predict usefulness on the target, and is it about transfer? (steps B to D)
3. Would even a perfect signal improve accuracy? (step F)
4. Does the corrected method improve accuracy? (step G and the fine-tuned table)
5. Does it help when pairs are wrong? (step H)

Give 95% intervals over **seeds**, using each seed's average over the four folds. `run_fixes.py --summary` does this.
An interval that includes 0 means "no clear difference", not "equal".
Describe the original implementation and its problems openly. Finding and testing them is part of the contribution.

## 8. Report back to the user

After each step, give the printed table, one sentence on what it means, and anything unexpected.
After steps A and B, **pause and show the user the results before starting the long runs.**
