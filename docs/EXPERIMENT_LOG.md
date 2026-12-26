# Experiment log

A record of every experiment we ran, what came out, and why we decided what to do next.
Newest status is at the top; the full history follows in order. Add to the end when you run something.

Raw summaries for the key runs are in [docs/results/](results/). Per-run outputs (`result.json`, training
curves, pair diagnostics) live in `results/` on Hashir's machine and are not in git, because they're large
and regenerable.

---

## Current status (2026-12-26, morning)

**Short version:** the project is now an empirical study. With the usual rule, a judge from the source domains never clearly beats random weights. On Reddit there was little to gain, and TGP overfits its judge; with narrow training data a corrected TGP gains 1 point, but training on the judge's data gives more. A judge with the target's own
labels gains at most about 3 points on images at lambda 1 (6.4 on PACS at lambda 10), while training on the same labels gains 15 to 22. Filtering noisy text labels looked good only because of an
untuned learning rate. Details: the last entry of this log. **HH-RLHF:** stopped at its fixed check. **Finished:** jobs A, B and C of 26 December (laptop), a control for model averaging, the gap check with step 2, and lambda 30 and 100. Nothing is running.

## Status on the afternoon of 2026-12-25 (partly superseded)

**Short version:** a code review found six problems in the original pipeline, and the corrected experiments are
done. TGP is not clearly better than simpler methods in any setting. A *perfect* pair signal does help (about +3
points over noise) once the pair loss is strong, but it uses target labels, and TGP's source-only signal does not
capture the gain. The original and corrected results must never go in one table.

| Setting | Result | Verdict |
|---|---|---|
| Original, frozen, 3 seeds | L2RW 66.6, SupCon-hard 66.6, TGP 65.9 | TGP does not beat its shuffled control |
| Original, fine-tuned, 3 seeds | ERM 83.5, TGP 83.3 | All 8 methods within 0.9 points |
| Corrected, frozen, 10 seeds | SupCon 64.9, ERM 64.7, TGP 64.6 | No clear difference (all within 0.5 points) |
| Corrected, fine-tuned, 3 seeds | TGP 82.9, SupCon-hard 82.0, ERM 81.5 | No clear difference (every interval includes 0) |

**Running:** `ft_oracle` (perfect signal vs noise with fine-tuning, 24 runs, Hashir's laptop, tonight).
**In progress:** a separate reward-modelling pilot, "Headroom First" (Hashir); code not pushed yet.
**Dropped:** Office-Home. Please do not run shards 2-4.
**Needed:** Bilal's `model.pt` files for corrected shard 4 (for model averaging; share them on Kaggle or Drive, not
GitHub). **Presentation: 28 December.**

---

## Background: what we are testing

Hypothesis from the proposal: when weighting hard cross-domain positive pairs for contrastive learning,
a pair's **transfer utility** is a better weight than feature distance. Transfer utility is the gradient
dot product between the pair's contrastive loss and the classification loss on a probe batch from a
*different* source domain.

Protocol, fixed for every experiment:
- PACS, leave-one-domain-out (4 folds: art_painting, cartoon, photo, sketch held out in turn).
- Each domain split 80/20 into train/val with a fixed seed. **Model selection uses only the source-domain
  val split**, and the reported number is target accuracy at the best source-val checkpoint. The target
  domain is never used for training or selection.
- All methods see identical batches: 32 images from each of the 3 source domains per step, with
  rotating roles (A, B give pairs, C is the probe).

Methods compared:

| Method | What it is |
|---|---|
| `erm` | cross-entropy only |
| `supcon` | + SupCon on the 64 hardest cross-domain same-class pairs, equal weights |
| `supcon_hard` | same pairs, weighted by hardness (1 − cosine similarity) |
| `pcl` | proxy-based contrastive loss (Yao et al., CVPR 2022) |
| `tgp` | **ours**: same pairs, weighted by transfer utility vs domain C |
| `tgp_shuffled` | ablation: TGP's weights randomly permuted across pairs |
| `tgp_samedomain` | ablation: probe drawn from pair domain A instead of C |
| `l2rw` | baseline (added 2026-12-05): pair-level Learning to Reweight, probe mixed from all sources |

---

## Run 1: Pilot sweep, frozen backbone (2026-11-27)

**Setup:** frozen ImageNet ResNet-18 with features cached once, plus a small trainable adapter and heads.
Default hyperparameters (λ = 0.5, floor 0.2, clip 3, probe = the 32 domain-C images already in the batch),
3000 steps, 7 methods × 4 folds × 3 seeds = 84 runs, ~36 min on a laptop RTX 4060.

**Why frozen:** the proposal says to begin with a frozen backbone and a trainable adapter. It's cheap
(~30 s per run), so we could test the whole pipeline and all baselines quickly.

| Method | Art | Cartoon | Photo | Sketch | Avg | Seed std |
|---|---|---|---|---|---|---|
| tgp_shuffled | 70.25 | 53.80 | 95.37 | 47.56 | **66.74** | 0.18 |
| supcon_hard | 70.05 | 53.30 | 95.53 | 47.31 | 66.55 | 0.11 |
| **tgp** | 70.70 | 51.96 | 96.15 | 46.88 | 66.42 | 0.22 |
| supcon | 70.59 | 52.82 | 95.71 | 46.07 | 66.30 | 0.52 |
| pcl | 69.45 | 52.94 | 96.21 | 45.92 | 66.13 | 0.67 |
| tgp_samedomain | 70.90 | 51.82 | 95.37 | 44.26 | 65.59 | 0.41 |
| erm | 68.86 | 53.57 | 95.73 | 43.45 | 65.40 | 0.19 |

**Result: negative.** Every contrastive method beats ERM by about 1 point, but **TGP doesn't beat its own
shuffled ablation**. So its per-pair weights carried no useful information.

**Decision:** before concluding anything, find out *why*. The proposal names "noisy utility estimate" as
the main risk, so we tested that first.

## Run 2: Utility noise diagnostic (2026-12-04)

**Question:** is the utility score just noise? We scored the same pairs against two independent probe
batches and checked whether they agree (`scripts/utility_noise.py`).

| Probe batch size | Rank correlation between the two scores | Sign agreement |
|---|---|---|
| 32 (what Run 1 used) | 0.20–0.24 | **0.59** (0.5 = coin flip) |
| 128 | 0.64–0.66 | 0.75–0.77 |
| 512 | 0.84–0.85 | 0.85–0.89 |

**Result:** at probe size 32 the weights were nearly random, which explains Run 1.

**Decision:** add a `--probe_size` option. The proposal explicitly allows changing probe aggregation,
so this is within scope. Then tune it properly.

## Run 3: Hyperparameter tuning + final frozen comparison (2026-12-05)

**Setup:** `scripts/overnight.py`, ~44 min. Tuning used source-val accuracy only, seed 0, averaged over the 4 folds:
- **Stage A:** λ ∈ {0.25, 0.5, 1, 2} for each contrastive method.
- **Stage B:** TGP probe size ∈ {32, 128, 512}.
- **Stage C:** floor × clip grid for TGP and for SupCon-hard. SupCon-hard got the same tuning so the
  comparison is fair.

The TGP ablations inherit TGP's settings. Then 3 seeds × 4 folds with the chosen settings.

Chosen settings ([selected_configs.json](results/selected_configs.json)):

| Method | λ | Other |
|---|---|---|
| supcon | 0.25 | |
| supcon_hard | 0.5 | floor 0.2, clip 3 |
| pcl | 0.25 | |
| tgp (+ ablations) | 0.25 | probe 128, floor 0, clip 3 |
| l2rw (added in Run 4) | 0.25 | probe 128 |

Note: source-val accuracy is close to saturated (all configs 88–89%), so tuning differences were small.
Probe 128 vs 512 differed by only 0.1 points.

Results (full table: [frozen_final_summary.txt](results/frozen_final_summary.txt)):

| Method | Art | Cartoon | Photo | Sketch | **Avg** | Worst | Seed std |
|---|---|---|---|---|---|---|---|
| l2rw *(Run 4)* | 69.69 | 53.56 | 95.91 | 47.22 | **66.59** | 47.22 | 0.37 |
| supcon_hard | 70.05 | 53.30 | 95.53 | 47.31 | **66.55** | 47.31 | 0.11 |
| tgp_shuffled | 70.12 | 53.28 | 95.41 | 45.57 | 66.09 | 45.57 | 0.83 |
| **tgp** | 70.62 | 52.92 | 95.89 | 43.97 | 65.85 | 43.97 | 0.28 |
| supcon | 70.12 | 53.21 | 95.35 | 44.46 | 65.78 | 44.46 | 0.48 |
| tgp_samedomain | 69.91 | 52.60 | 95.47 | 44.33 | 65.58 | 44.33 | 0.45 |
| pcl | 69.22 | 53.77 | 95.39 | 43.69 | 65.52 | 43.69 | 0.57 |
| erm | 68.86 | 53.57 | 95.73 | 43.45 | 65.40 | 43.45 | 0.19 |

Paired comparison (same fold and seed, 12 pairs): TGP vs SupCon-hard −0.70 (wins 6/12),
vs shuffled −0.25 (5/12), vs SupCon +0.07 (7/12), vs ERM +0.45 (7/12).

**Result: still negative**, even with a less noisy probe. TGP is best on Art and Photo, but much worse on
Sketch (44.0 vs 47.3). Utility and hardness are uncorrelated (rank correlation ≈ 0.01), so TGP really
does pick different pairs; it just doesn't pick better ones.

**Sanity check:** SupCon-hard and ERM reproduced Run 1 to 2 decimal places. The pipeline is deterministic,
so differences between methods aren't run-to-run noise.

## Review and replanning (2026-12-05)

We had the idea reviewed for novelty and scope. Conclusions:
- **Novelty:** it's a new combination, not a fully new idea. Our score is essentially Learning to
  Reweight (Ren et al. 2018) applied to pairs, plus MLDG-style domain splits. That's fine for a course
  project, but a reviewer will ask for an L2RW baseline.
- **Main risk:** small, noisy gains, which we already saw. So the analysis has to stand on its own if the
  method loses.

Decisions, with only 2 weeks left:

| Decision | Reason |
|---|---|
| Add the **L2RW baseline** | It's the obvious reviewer question: does the "transfer" part add anything beyond plain L2RW? |
| Add an **oracle study** (analysis only) | Directly tests the core assumption: does "helps another source domain" predict "helps the unseen domain"? Useful whatever the accuracy numbers show |
| Move to **fine-tuning the backbone** | With a frozen backbone every method sat within 1.2 points of ERM. Fine-tuning gives pair weighting a real chance to change the features. The proposal lists it as the next step |
| **Cut** extra datasets, DomainNet, CLIP, hard negatives | Don't fit in 2 weeks of compute. Depth on PACS + analysis beats breadth |
| Keep TGP's utility computed **on the adapter only** when fine-tuning | As in the proposal; keeps scoring cheap |

## Run 4: Oracle study + L2RW (night of 2026-12-06)

### Oracle study (`scripts/oracle_study.py`, full output: [oracle_summary.txt](results/oracle_summary.txt))

For hard pairs at 4 points in training (steps 100, 500, 1500 and 3000 of a SupCon model), 4 folds × 3 seeds
× 30 batches, we compared each signal with the **oracle**: the pair's utility against the *entire held-out
target domain*. Target labels are used only for this measurement, never for training.

| Signal | Rank correlation with oracle | Top-25% that help the target (base rate 52%) |
|---|---|---|
| TGP probe, all of domain C | 0.20 | 61% |
| TGP probe, 128 images (what we train with) | 0.16 | 60% |
| Cosine version | 0.19 | 62% |
| Same-domain probe | **0.23** | **62%** |
| Mixed all-source probe (L2RW) | 0.17 | 60% |
| **Hardness (feature distance)** | **0.01** | 52% |
| Random | 0.00 | 52% |

Findings:
1. **Gradient utility predicts target usefulness; hardness doesn't at all.** At the level of the signal,
   this answers the research question in TGP's favour.
2. **It isn't transfer-specific.** A same-domain probe predicts as well or better, so the signal means
   "helps classification in general", not "helps a different domain."
3. **It fades during training:** 0.36–0.46 at step 500, about 0 at step 3000. TGP's weights are
   uninformative for the second half of training.
4. **It's near zero when Sketch is held out** (0.04–0.06, vs 0.3–0.4 for Photo). That's exactly where TGP loses.
5. **The probe domain matters.** For an Art target, a Photo probe gives 0.47 but a Cartoon probe 0.11.
6. **The cosine form gives no gain** over the dot product.

**Decision:** skip the planned cosine-form training variant (finding 6).

**Open question for the report:** hardness has no relationship with target usefulness, yet SupCon-hard is
best on Sketch. Its gain must come from something else, for example more alignment pressure overall.

### L2RW, frozen backbone

Tuned the same way (λ 0.25, probe 128); 3 seeds. **66.59 avg, tied best with SupCon-hard.** A mixed
all-source probe does at least as well as TGP's rotating cross-domain probe, consistent with finding 2.

## Run 5: Fine-tuned ResNet-18 pilot (night of 2026-12-06)

**Setup:** ResNet-18 trained end to end (DomainBed protocol): 5000 steps, backbone lr 5e-5, heads lr 1e-3,
frozen BatchNorm, mixed precision, GPU-side augmentation. Same splits and batches as before. Each method
reuses its frozen-stage settings, because there was no time to re-tune. Seed 0, 4 folds, 5 key methods =
20 runs, ~4.7 h on the laptop.

Results (full table: [finetune_pilot_summary.txt](results/finetune_pilot_summary.txt)):

| Method | Art | Cartoon | Photo | Sketch | **Avg** | Worst | ms/step |
|---|---|---|---|---|---|---|---|
| **erm** | **84.28** | 76.83 | 95.51 | **80.25** | **84.22** | 76.83 | 119 |
| supcon_hard | 82.91 | 77.35 | **95.87** | 78.32 | 83.61 | 77.35 | 127 |
| tgp_shuffled | 81.49 | **78.11** | 95.57 | 78.75 | 83.48 | **78.11** | 196 |
| l2rw | 81.15 | 76.79 | 95.63 | 76.99 | 82.64 | 76.79 | 194 |
| **tgp** | 81.84 | 74.87 | 95.33 | 77.98 | 82.51 | 74.87 | 196 |

Findings:
- **Fine-tuning raises everything a lot** (~65% → ~84% avg; Sketch 44% → 80%). Our ERM 84.2 is in the
  normal published range for ResNet-18 on PACS, so the pipeline looks sound.
- **ERM is best and TGP is last.** TGP is again below its shuffled ablation. This matches the DomainBed
  finding (Gulrajani & Lopez-Paz, "In Search of Lost Domain Generalization") that well-tuned ERM is hard to beat.
- TGP scoring costs **+65% training time** (196 vs 119 ms/step).
- 5000 steps is enough: validation changes by only +0.3% over the last 1000 steps.

**Caveats:** one seed only. The contrastive methods use λ values tuned for the frozen backbone, which may
be too strong once the backbone itself is trained.

**Decision:** run the remaining 76 runs of the fine-tuned grid on the 5 Kaggle accounts
([KAGGLE.md](../KAGGLE.md)). Possibly re-check λ first (see open decision at the top).

---

## Where things are in the code

| Thing | File |
|---|---|
| Core method: utility via one JVP for all pairs (unit-tested against per-pair gradients) | `tgp/utility.py`, `tests/test_utility.py` |
| All methods and the training loop (frozen and fine-tuned) | `tgp/train.py` |
| Frozen tuning + final comparison | `scripts/overnight.py` |
| Fine-tuned grid (supports `--shard`) | `scripts/finetune_sweep.py` |
| Oracle study / noise diagnostic | `scripts/oracle_study.py`, `scripts/utility_noise.py` |
| Results tables | `scripts/aggregate.py --results <folder>` |

## How to add an entry

Add a new `## Run N: <name> (<date>)` section at the end with: **Setup** (what and why), the results
table, **Result**, and **Decision** (what we do next and why). Update "Current status" at the top.

## Run 6: Fine-tuning λ check (2026-12-06, 10:40–12:23)

**Why:** in Run 5 every contrastive method used the λ tuned on the frozen backbone. A fine-tuned backbone
may want a weaker contrastive term, and we didn't want anyone to say the contrastive methods were
handicapped against ERM.

**Setup:** TGP and SupCon-hard fine-tuned at λ = 0.1 (seed 0, 4 folds, 8 runs, `run_lamcheck.bat`).
`scripts/select_finetune_lambda.py` picks λ per method by mean **source-val** accuracy only, and writes
`configs/finetune_configs.json`. TGP's ablations follow TGP's λ.

| Method | λ | Source val (decides) | Target avg (info only) |
|---|---|---|---|
| TGP | 0.25 | 96.23 | 82.51 |
| TGP | **0.1** ✓ | 96.28 | 83.02 |
| SupCon-hard | 0.5 | 96.19 | 83.61 |
| SupCon-hard | **0.1** ✓ | 96.37 | 84.04 |

Fine-tuned seed-0 table after the switch:

| Method | Art | Cartoon | Photo | Sketch | **Avg** |
|---|---|---|---|---|---|
| erm | 84.28 | 76.83 | 95.51 | 80.25 | **84.22** |
| supcon_hard (λ 0.1) | 85.21 | 78.07 | 95.09 | 77.81 | 84.04 |
| tgp (λ 0.1) | 81.40 | 75.47 | 95.75 | 79.46 | 83.02 |
| l2rw (λ 0.25) | 81.15 | 76.79 | 95.63 | 76.99 | 82.64 |

**Result:** a smaller λ helps both methods a little. SupCon-hard nearly ties ERM; TGP is still ~1 point
behind both. Source-val differences were tiny (0.05–0.18 points), so the choice is weakly determined.

**Decision:** use λ = 0.1 for TGP (and its ablations) and SupCon-hard in the fine-tuned grid. Old λ runs
were moved to `results/finetune_resnet18_superseded/`. Seed-0 runs still to do: supcon, pcl,
tgp_samedomain, tgp_shuffled.

**Open:** L2RW, SupCon and PCL still use the frozen-stage λ (0.25). They weren't re-checked, which is
slightly unfair to them (especially L2RW, the key baseline).

## Run 7: λ check for L2RW, SupCon, PCL + complete seed-0 row (night of 2026-12-08, 23:31–05:35)

**Why:** after Run 6 only TGP and SupCon-hard had a fine-tuning λ check, which is unfair to the other
baselines (especially L2RW). We gave every contrastive method the same check, and also ran the two TGP
ablations at seed 0, so the whole seed-0 row is done locally and Kaggle only needs seeds 1-2.

**Setup:** `run_lamcheck2.bat`. SupCon and PCL at λ 0.25 and 0.1, L2RW at 0.1 (its 0.25 run existed),
then `select_finetune_lambda.py --methods l2rw supcon pcl` on **source val only**, then TGP's ablations
at λ 0.1. 28 runs, 0 failures.

| Method | λ 0.25: source val / target | λ 0.1: source val / target | Chosen |
|---|---|---|---|
| L2RW | **96.15** / 82.64 | 95.88 / 83.89 | 0.25 |
| SupCon | **96.52** / 83.80 | 96.47 / 84.34 | 0.25 |
| PCL | 96.42 / 83.36 | **96.55** / 82.77 | 0.1 |

**Important caveat for the report:** in all three cases source validation picked the λ that is *worse* on
the held-out domain (by 0.5–1.3 points). Source-val gaps were tiny (0.05–0.27 points), so the choice is
close to a coin flip. This is the known weakness of training-domain validation (DomainBed reports the
same). We still follow the protocol, because choosing on target accuracy would be cheating. But it means
fine-tuned differences of about ±1 point are within what λ selection alone can swing.

Final fine-tuning configs ([finetune_configs.json](results/finetune_configs.json)):

| Method | λ | Other |
|---|---|---|
| supcon | 0.25 | |
| supcon_hard | 0.1 | floor 0.2, clip 3 |
| pcl | 0.1 | |
| tgp (+ ablations) | 0.1 | probe 128, floor 0, clip 3 |
| l2rw | 0.25 | probe 128 |

**Complete seed-0 fine-tuned table** ([finetune_seed0_summary.txt](results/finetune_seed0_summary.txt)):

| Method | Art | Cartoon | Photo | Sketch | **Avg** | Worst | ms/step |
|---|---|---|---|---|---|---|---|
| erm | 84.28 | 76.83 | 95.51 | **80.25** | **84.22** | 76.83 | 119 |
| supcon_hard | **85.21** | **78.07** | 95.09 | 77.81 | 84.04 | **77.81** | 130 |
| supcon | 83.35 | 77.52 | 95.57 | 78.75 | 83.80 | 77.52 | 125 |
| **tgp** | 81.40 | 75.47 | 95.75 | 79.46 | 83.02 | 75.47 | 197 |
| pcl | 80.96 | 77.01 | **95.93** | 77.20 | 82.77 | 77.01 | 118 |
| tgp_shuffled | 82.62 | 76.62 | 95.33 | 76.41 | 82.74 | 76.41 | 192 |
| l2rw | 81.15 | 76.79 | 95.63 | 76.99 | 82.64 | 76.79 | 194 |
| tgp_samedomain | 82.57 | 76.54 | 93.95 | 77.04 | 82.52 | 76.54 | 193 |

**Result (seed 0 only):** ERM, SupCon-hard and SupCon form the top group (83.8–84.2). TGP is in the middle
group. For the first time TGP is slightly *above* both of its ablations (+0.3 over shuffled, +0.5 over
same-domain), but these gaps are smaller than the λ-selection noise above, so they need seeds 1-2 before
reading anything into them.

**Decision:** configs are final. The team runs seeds 1-2 on Kaggle (64 runs, [KAGGLE.md](../KAGGLE.md)).

## Run 8: Fine-tuned grid complete, 3 seeds (2026-12-23 / 24)

**Setup:** seeds 1-2 of the fine-tuned grid (64 runs) split into 5 shards: shard 0 (mbh2006, Kaggle),
shard 2 (Hashir, Kaggle via the API), shards 3-4 (Haseeb, Kaggle), shard 1 (Hashir, locally overnight).
Every returned zip was checked against its assigned run list and the agreed configs before merging
(all exact matches, 0 failed runs). Combined with the local seed-0 row: 8 methods x 4 folds x 3 seeds =
96 runs. Final table: [finetune_final_summary.md](results/finetune_final_summary.md).

| Method | Art | Cartoon | Photo | Sketch | **Avg ± std** | Worst |
|---|---|---|---|---|---|---|
| erm | 83.33 | 78.17 | 95.83 | 76.75 | **83.52 ± 0.63** | 75.62 |
| **tgp** | 82.98 | 76.08 | 95.81 | **78.14** | **83.25 ± 0.47** | 76.08 |
| supcon_hard | 83.12 | 77.36 | 95.01 | 77.30 | 83.20 ± 1.31 | 76.86 |
| supcon | 82.88 | 77.01 | 95.59 | 76.90 | 83.09 ± 0.61 | 76.49 |
| pcl | 81.23 | 77.93 | 95.93 | 76.91 | 83.00 ± 0.21 | 76.84 |
| l2rw | 82.05 | 77.49 | 95.35 | 77.08 | 82.99 ± 0.35 | 76.83 |
| tgp_samedomain | 82.13 | 77.45 | 94.89 | 76.62 | 82.77 ± 0.38 | 76.45 |
| tgp_shuffled | 82.86 | 77.26 | 95.97 | 74.57 | 82.66 ± 0.84 | 74.57 |

Paired over 12 (fold, seed) pairs, TGP minus: ERM −0.27 (4 wins / 1 tie / 7 losses, Wilcoxon p = 0.41),
SupCon-hard +0.05 (p = 1.00), SupCon +0.16 (p = 0.52), PCL +0.25 (p = 0.73), L2RW +0.26 (p = 0.57),
same-domain +0.48 (p = 0.34), shuffled +0.59 (p = 0.68).

**Result:** under fine-tuning, **all 8 methods are within 0.9 points and no difference is significant**.
TGP is 2nd (behind ERM), which matches the DomainBed finding that well-tuned ERM is hard to beat. The one
consistent difference is **Sketch**, the hardest domain: TGP is best of all methods there (78.1 vs ERM 76.8,
shuffled 74.6), the reverse of the frozen-backbone result. Seed 0 alone had TGP 4th, so single-seed rankings
were misleading.

Frozen-backbone paired tests (same script, [frozen_final_table.md](results/frozen_final_table.md)): TGP vs
L2RW −0.75 (4/12 wins, p = 0.18), vs SupCon-hard −0.70 (p = 0.52), vs shuffled −0.25 (p = 0.90).

**Decision:** PACS is final. Add a second dataset (Office-Home) to test whether this holds beyond PACS
(Run 9), plus the oracle study on the fine-tuned backbone and a pair gallery.

## Run 9: Office-Home, fine-tuned ResNet-18 (in progress, started 2026-12-24)

**Setup:** Office-Home (65 classes; Art, Clipart, Product, Real World; 15,588 images), same 80/20 split
recipe and fine-tuning protocol as PACS, settings from `configs/finetune_configs.json` (not re-tuned).
5 core methods (ERM, TGP, SupCon-hard, L2RW, TGP-shuffled) x 4 folds x 3 seeds = 60 runs, 12 per shard.
Shards 0-1 run locally (Hashir); shards 2-4 on Kaggle ([KAGGLE.md](../KAGGLE.md)). Smoke test passed
(60 steps on Clipart).

## 2026-12-24: Code review, corrected pipeline (branch `probe-and-loss-fixes`)

A code review found six problems in the pipeline used for Runs 1-9 (details:
[CLAUDE_CODE_INSTRUCTIONS.md](../CLAUDE_CODE_INSTRUCTIONS.md) on the fixes branch). We checked each against the
code and real results; **all six are confirmed**:

| # | Problem | How confirmed |
|---|---|---|
| 1 | The probe is not held out: probe images come from the source training split | code: probe sampled from `train_idx` |
| 2 | SupCon denominator repels same-class images | step A: 54-87% of the push-away force lands on same-class images late in training |
| 3 | Probe draws / weight shuffles use the batch generator, so methods see different batches | code |
| 4 | Same-domain probe never uses the last source domain | code (`roles()`) |
| 5 | Weights are rescaled after clipping; at floor 0 one pair can get weight 64 | real runs: fine-tuned TGP/L2RW max weight = 64.0 |
| 6 | No positive utility -> full uniform alignment | code |

**Superseded statements** in earlier entries: "the probe is a held-out source domain" (it was not, problem 1);
"all methods see identical batches" (false for TGP, its ablations and L2RW, problem 3; adds noise, not bias);
the same-domain comparisons (unbalanced, problem 4; use step B instead); "bounded weights" at floor 0 (problem 5).
Runs 1-9 remain valid as results of the **original implementation** and are reported as such; corrected runs go
to `results/fixes/`, `results/oracle_fixed/`, `results/oracle_finetuned/` and are never mixed with them.

**Install checks:** the fixes are off by default; all 7 tests pass; with defaults the corrected code reproduces
a finished frozen TGP run exactly (43.83% -> 43.83%, whole training curve within 6e-8). Office-Home support
(our later change, missing from the review's zip) was merged back by hand.

**Step A (diagnostics, [stepA_diagnostics.txt](results/fixes/stepA_diagnostics.txt)):** selected checkpoints are
late (best_step/steps 0.75-1.0), so fading of the signal *can* explain the accuracy results; max weight far above
the intended 3 (up to 64); same-class share of repulsion 0.14-0.17 at the start, 0.54-0.87 at the end.

**Step B (is the signal about transfer?, [stepB_unseen_domain.txt](results/fixes/stepB_unseen_domain.txt)):** 36
runs, the probe domain never trained on.

| step | unseen_domain | unseen_same | trained_same | hardness |
|---|---|---|---|---|
| 100 | 0.395 | 0.326 | 0.300 | 0.046 |
| 500 | 0.271 | 0.119 | 0.088 | 0.007 |
| 1000 | 0.202 | 0.214 | 0.198 | 0.081 |
| 1500 | 0.197 | 0.127 | 0.089 | 0.013 |
| 2000 | 0.210 | 0.090 | 0.030 | -0.003 |
| 3000 | 0.183 | 0.068 | 0.044 | -0.022 |

On average an unseen-domain probe predicts target usefulness better than a same-domain probe (+0.07 to +0.15),
and it does not fade to zero. But the advantage is **not consistent** (positive in only 53-58% of runs) and comes
mostly from Photo as target (late training 0.49 vs 0.12; Sketch 0.10 vs 0.04; Art 0.15 vs 0.16; Cartoon 0.04 vs
0.06). Probing training images hid a small amount of signal (unseen_same - trained_same = +0.02 to +0.06 late).
~~This **revises** the earlier "not transfer-specific" conclusion to "transfer-specific for some domain pairs".~~
**Correction (2026-12-25):** the 12 (target, probe) setups are 6 mirrored pairs, because swapping target and probe trains on the same
two domains. Averaged over all steps and over those 6 pairs the difference is +0.09 [-0.20, +0.37]: no clear difference, so step B does not show that the
signal is transfer-specific.

**Fine-tuning additions (before the corrected Kaggle runs):** `--ema_decay` (EMA of the weights, evaluated
alongside the normal model; decay 0.999 fixed in advance) and `--save_model` (final model + EMA, fp16). Verified:
the normal model's training is identical with or without EMA. The corrected fine-tune stage was matched to
`finetune_sweep.py` (eval every 500 instead of 250, diagnostics every 50).

**Next:** steps C-I on the laptop (`run_fixes_night.bat`); corrected fine-tuned comparison (72 runs) on Kaggle
([KAGGLE.md](../KAGGLE.md)).

**Update (2026-12-24):** the corrected fine-tuned grid also includes gated TGP and gated TGP-shuffled (24 runs,
96 in total), decided **before any corrected result existed**: plain TGP in the corrected grid still has problems
5-6, and the gated pair is needed to tell "better pairs" from "less alignment". The gated runs are appended after
the 72 core runs, so each shard finishes the core comparison first.

## 2026-12-24 (evening): corrected frozen steps C, E, F; cross-hardware reproducibility

**Step C (oracle study, probe held out, fixed sampling; [results/oracle_fixed/all]):** 12 runs, 6 checkpoints.
Rank correlation with target utility: mixed all-source probe 0.26, TGP probe (all of C) 0.22, same-domain 0.21,
TGP 128-image probe 0.18, hardness 0.01. The signal still **fades to ~0 by step 3000** (TGP 0.43 -> 0.02). The
share of hard pairs that help the target is 0.53, falling to 0.48 late. "Same pairs, probe from each source
domain": no clean similarity pattern (Art target: Sketch probe 0.49 > Photo 0.43; Sketch target: Photo 0.36).

**Step E (lambda tuning on source val, 192 runs):** chosen lambda = 0.03 for SupCon, SupCon-hard, L2RW, TGP and
gated TGP, 0.1 for PCL. Source val falls as lambda grows, and **0.03 is the edge of the grid** (not extended, to
avoid changing settings after seeing results).

**Step F (headroom: can any pair weighting help?, 160 runs, tested on half the target):** a perfect oracle signal
gives 65.07, plain SupCon 65.50, ERM 65.38, TGP 64.77; accuracy is flat across signal quality (noise 64.87 ...
perfect 65.07). All intervals vs TGP include 0; seed std ~1 point. ~~Main finding: pair weighting has no headroom in
this (frozen) setting.~~ **Superseded on 2026-12-25:** this used lambda 0.03, where the pair loss is too weak to matter;
see the lambda sweep below.

**Cross-hardware reproducibility (original implementation):** Hyder re-ran original fine-tuned shard 1 on Kaggle
(T4); our copy ran on the laptop (RTX 4060). Same code, seeds and settings, yet **0 of 13 runs match**: mean
|difference| 1.87 points, max 6.6 (often a different checkpoint is selected). Fine-tuning is not bit-reproducible
across GPUs, so single-run noise (~+-2 points) exceeds every fine-tuned method gap (0.9 points). The original table
keeps our copy; Hyder's is kept for this comparison only (`docs/results/shard1/` on main).

**Corrected fine-tuned grid:** shards 0, 1, 2 (Hashir, Kaggle) and 4 (Bilal) verified: 77/96 runs. Shard 3 running.
Note: one step-G run (113) has an invalid `ms_per_step` (the laptop slept ~1.5 h mid-run); its accuracy is unaffected.

**Update (2026-12-24, 23:35): same-hardware reproducibility.** Hyder independently ran corrected shard 2 on his
Kaggle account (pushed as `fixes_finetune_shard_2_additional.zip`). Compared with our copy (Hashir's Kaggle): the
timings differ (e.g. 141.32 vs 142.75 ms/step), so these are separate runs, yet **all 19 runs and their full
training curves are identical**. Together with the 0/13 match between laptop (RTX 4060) and Kaggle (T4) for original
shard 1, this shows the code is reproducible on the same GPU type; differences arise only across hardware. All
corrected fine-tuned shards ran on Kaggle T4s, so the corrected grid is internally consistent. The original grid
mixed laptop (seed 0) and T4 (seeds 1-2) runs, which adds noise but not bias. We keep our copy of shard 2 in the
merged results.

## 2026-12-25: overnight results (corrected pipeline)

All tables are in `docs/results/fixes/`. Intervals are 95% over seeds; one that includes 0 means "no clear difference".

**Lambda sweep (`lamsweep_summary.txt`; frozen, 3 seeds, tested on half of the target).** Perfect signal minus noise:

| lambda | Perfect | Noise | Difference | TGP | SupCon |
|---|---|---|---|---|---|
| 0.03 | 64.87 | 65.37 | -0.50 [-1.13, +0.13] | 65.04 | 65.75 |
| 0.3 | 66.06 | 64.75 | +1.32 [+0.53, +2.10] | 65.56 | 65.63 |
| 1.0 | 68.88 | 65.65 | +3.23 [+1.63, +4.83] | 64.35 | 65.21 |
| 3.0 | 69.25 | 66.42 | +2.84 [-0.12, +5.79] | 66.09 | 65.94 |

ERM: 65.61. So the "no headroom" reading of step F was wrong: it only tested lambda 0.03. At lambda 1, TGP is below
random weights (-1.31 [-2.26, -0.35]). **Caveat:** the perfect signal uses labels from the target domain, so part of
its gain may simply be target labels leaking in. We have no control for that here.

**Step G, corrected frozen comparison (`core_summary.txt`, 10 seeds, 400 runs):** all 10 variants lie between 64.40
and 64.87. TGP 64.62, TGP-shuffled 64.70, gated TGP 64.53, gated shuffled 64.72. No clear difference.
**Note:** this ran at lambda 0.03 (0.1 for PCL), where the pair loss is almost off, so it could hardly have shown a difference between methods.

**Corrected fine-tuned comparison (`finetune_corrected_summary.txt`, 3 seeds, 96 runs, complete):** TGP 82.87, gated
shuffled 82.45, TGP-shuffled 82.09, SupCon-hard 82.02, gated TGP 81.78, ERM 81.54, SupCon 81.40, L2RW 81.33. TGP is
first, but every interval includes 0. EMA weights: +0.36 [-0.08, +0.79] over normal weights.

**Wrong-class pairs (`corrupt_summary.txt`, `badpairs_summary.txt`):** accuracy barely changes with up to 40% wrong
pairs. Low utility does not flag them (AUROC 0.51-0.55, chance is 0.5); feature distance does (0.85-0.94).

**Class-style shortcut (`shortcut_summary.txt`):** SupCon beats ERM by about 1 point when 30% of off-domain images are
kept (lambda 1 and 3), but not at 100%, 10% or 5%. The gap does not grow as the shortcut gets stronger.

**Step D (corrected loss):** hard pairs that help the target rise from 52.9% to 54.5%; the signal still fades.
**Step I (old loss, fixed sampling):** TGP 65.04, SupCon 65.09, TGP-shuffled 65.13.

**Oracle study with fine-tuning (1 seed, indicative):** the signal does not fade steadily as it does with the frozen
backbone, but it varies a lot between checkpoints (Sketch: 0.48, -0.30, 0.77, 0.84).

**Shard 3 correction:** Hashir's copy finished at 22:32 on 24 December, before it was restarted by mistake. All 19
runs passed the checks.

## 2026-12-25 (afternoon): from "our method" to an empirical study

**Decision:** the project becomes a study of when gradient-based data weighting helps on an unseen domain and why it fails, with TGP as
the main case. Overview, open questions and instructions: [EMPIRICAL_STUDY.md](../EMPIRICAL_STUDY.md), branch `empirical-study`.

**New stages, fixed before any of their results:**
- `dial` (frozen, lambda 1, half-target test, 5 seeds, 220 runs; Hashir's laptop): `erm_target` (ERM + cross-entropy on the labelled target
  half that the perfect signal uses), signal quality 0, 0.1, 0.2, 0.4, 0.7 and 1, TGP and TGP-shuffled with their measured agreement with the
  target utility, ERM and SupCon.
- `confirm` (fine-tuned, new seeds 3-7, 60 runs; team, on Kaggle): ERM, TGP, TGP-shuffled. Judged on the new seeds only.

The frozen stages need the original `data/pacs_resnet18_feats.pt`: `prepare_pacs.py` draws unseeded random crops, so a rebuilt file differs.

## 2026-12-25 (night): results of the empirical study

All differences are in points of target accuracy with 95% t-intervals, over 5 seeds for images (unless stated) and over 6 targets for text.

| Test | Main result | Prediction |
|---|---|---|
| `dial`, PACS, lambda 1, 220 runs | perfect judge - random +2.85 [+2.00, +3.71]; training on the same labels +22.24 [+21.40, +23.09]; TGP - random -1.04 [-1.65, -0.42] | - |
| `confirm`, fine-tuned, new seeds, 60 runs | TGP - ERM +0.02 [-1.68, +1.72]; TGP - shuffled -0.35 [-1.11, +0.41]: **the early lead is not confirmed** | failed |
| `ft_oracle`, fine-tuned, 3 seeds | perfect judge - random -0.76 [-4.62, +3.09]: too wide to decide | unclear |
| Gradient size, PACS, 140 runs (Bilal) | TGP without gradient size - TGP -0.20 [-1.23, +0.83]; TGP - random -0.61 [-1.46, +0.25] | failed |
| Office-Home, whole-half judge | perfect judge - random +0.34 [-0.31, +0.98] with pairs | - |
| Pairs or examples, PACS, 160 runs | gain of the perfect judge: examples - pairs +0.11 [-1.60, +1.82] | failed |
| Pairs or examples, Office-Home, 160 runs | +0.78 [+0.58, +0.98] | direction held, small |
| Cosine at step 100 against the gain, 14 settings | rank correlation -0.26 (images only: -0.02) | failed |
| Wrong judge labels, Reddit (SHP) | 40% wrong: TGP -2.92 [-3.53, -2.32], judge-only training -3.32 [-4.79, -1.84] | held |
| Wrong judge labels, PACS, 140 runs | 40% wrong: TGP -0.53 [-2.48, +1.41], direct training -7.08 [-8.92, -5.24] | **failed** |
| Filtering on SHP, learning rate tuned per method | 40% flips: filter - all -0.96 [-2.39, +0.47]; it was +5.17 with one untuned rate | the earlier gain was not real |

**TGP against random weights on PACS.** Seeds 0-2 were in the first experiment (-1.31). Pooling the seven later seeds (3, 4, 10-14) gives -0.62 [-1.16, -0.07].
This pooling was not planned, so it is suggestive only.

**Same seeds, different GPU.** Bilal's Kaggle runs and the judge-label runs on the laptop share seeds 10-14, `tgp` and `random`. Single runs differ by up to 4.8 points,
the averages by 0.1 (`tgp`) and 0.5 (`random`). So we compare runs only within one type of GPU, and these two sets do not count as independent evidence.

**Prepared for 26 December (branch `dec26`, plan in `DEC26.md`, no run started):** A, is the perfect judge's gain about the class mix? B, do stronger weights help?
C, does a judge from more unseen domains help?

**Averaging the 96 fine-tuned models** ([average_models.txt](results/fixes/average_models.txt), evaluation only; run just after midnight). One model: 82.26 on average. The weights of the
8 methods of one seed averaged into one network: 84.32. Averaged predictions of 3 ERM models 83.31, of ERM + SupCon + TGP 83.58, of all 24 models 84.15. So averaging helps
by about 2 points, and mixing methods adds only 0.3 at equal size. There is no control of 8 ERM models and no interval. The first attempt stopped because a second
pinned copy of the images did not fit in memory; the rerun switched pinning off, which changes no numbers.

**HH-RLHF (26 December, 00:13): stopped by the rule fixed in advance.** Plain training reaches 52.1% on average over the 4 unseen domains (39.9, 56.5, 54.0, 57.9);
the plan requires 55%. No filtering or weighting result exists. The tuned version, which lacks this rule, was started by the queue and stopped before it wrote anything.
Details: `headroom/RESULTS.md`.

**Jobs A, B and C also run on the laptop (26 December, from 01:17).** Same code (commit 3224fe1) and settings as the Kaggle package. Decided before the first run: a job that is complete
on the laptop is the main result, and Kaggle runs of the same job are a second, separate table ([LAPTOP_NOTE.md](results/26dec/LAPTOP_NOTE.md)). A control for averaging follows
(20 fine-tuned ERM runs, `scripts/erm8.py`, rules written in the script before any run).

**Job C, more judge subreddits (30 of 30 parts, 330 tuned runs, [summary_C.txt](results/26dec/summary_C.txt)).** 95% intervals over the 6 targets.

| Comparison | Result | |
|---|---|---|
| 1. Agreement with the true usefulness, 8 judge subreddits - 1 | +0.136 [+0.068, +0.203] | more judges agree better |
| 2. Accuracy, TGP with 8 judges - random weights | -1.45 [-2.36, -0.54] | TGP is **worse** than random |
| 3. Accuracy, TGP with 8 judges - plain training on the same extra pairs | -1.74 [-2.76, -0.71] | TGP is worse |
| TGP with 8 judges - 1 judge (secondary) | +0.46 [+0.20, +0.72] | small gain |
| Plain training with the extra pairs - without (secondary) | +0.11 [-0.06, +0.27] | no clear gain |

More judge subreddits make the judge better, but TGP stays below random weights on average with 1, 2, 4 and 8. The agreement also fades: with 8 judges it is 0.64 at step 50 and -0.02 at step 1450.
Checks: every planned part once, planned settings, one GPU, no rate at the edge of the grid, main numbers recomputed from the raw files. Repeating a TGP run with a high learning rate inside a
different group of runs changes the weights by up to 37% (rounding); six full parts run again gave identical accuracies.

**Job B, stronger weights (200 of 200 runs, [summary_B.txt](results/26dec/summary_B.txt)).** Perfect judge on examples, whole target half, against random weights at the same lambda.

| Dataset | lambda | Perfect - random | Share of direct training |
|---|---|---|---|
| PACS | 3 | +5.11 [+3.72, +6.49] | 23% [17, 28] |
| PACS | 10 | +6.41 [+5.46, +7.36] | 28% [24, 32] |
| Office-Home | 3 | +1.87 [+1.33, +2.41] | 12% [9, 16] |
| Office-Home | 10 | +2.03 [+0.70, +3.36] | 13% [5, 21] |

By the rule fixed in advance (one third), the main claim holds. But "at most 3 points" is only true at lambda 1, so the paper and slides now say this. On PACS the share still rises at the largest lambda we tried.

**Job A, class mix (240 of 240 runs, [summary_A.txt](results/26dec/summary_A.txt)).** PACS, lambda 1.

| Difference | Pairs | Examples |
|---|---|---|
| 1. class part only - random | -0.40 [-1.34, +0.54] | +0.90 [-0.15, +1.96] |
| 2. perfect - part within classes | +1.42 [+0.61, +2.23] | +2.43 [+0.96, +3.90] |
| 3. class mix without a judge - random | -0.72 [-1.38, -0.05] | -0.26 [-0.97, +0.45] |
| part within classes - random | +1.43 [+0.57, +2.30] | +0.54 [-0.31, +1.38] |
| Verdict by the rule | **not supported**: useful pairs within a class | **unclear** |

Our written expectation, that the class part helps, failed for pairs and is unclear for examples. Class-balanced accuracy gives the same two verdicts.

**Control for averaging (20 new ERM runs, [average_erm8.txt](results/26dec/average_erm8.txt)).** Averaged predictions of 8 methods 83.89, of 8 ERM models 83.74: +0.15 [-0.46, +0.76] over the
4 targets, no clear difference. So most of the gain comes from averaging, not from mixing methods. ERM seeds 3-7 ran on the laptop, seeds 0-2 on Kaggle. Averaging of *weights* (84.32) still has no control.

**Checks for A and B:** every planned run once, all settings equal to the plan, one GPU type, main numbers recomputed from the raw files. The PACS runs that existed before are reproduced exactly, so they are not new
evidence. All runs: [runs_A_B_erm8.csv](results/26dec/runs_A_B_erm8.csv).

**Pair content, Hyder (160 of 160 runs, branch `pair-content`, plan `PAIR_CONTENT.md` committed before the runs).** PACS, frozen, lambda 1, new seeds 20-29, Kaggle T4. Every partner is replaced by a random image
of a wrong class; the judge keeps its correct labels.

| Comparison | Result |
|---|---|
| Perfect judge - random, correct pairs | +2.86 [+2.04, +3.68] |
| Perfect judge - random, wrong-class pairs | -0.14 [-0.83, +0.54] |
| Difference of the two gains (main) | +3.00 [+1.93, +4.06], above 0 in all 10 seeds |
| Random weights, correct - wrong pairs (**not planned**) | +0.17 [-0.52, +0.85] |

The prediction held: the gain of the perfect judge needs correct pairs. It also confirms the +2.85 of seeds 0-4 on ten new seeds and another GPU. Limit: replaced partners are random, the original ones are hard pairs.
Checked by us: Hyder's verifier and all 23 tests pass, the feature file is the same as ours (SHA-256), and the numbers were recomputed from the raw files.

**Why was Reddit negative? Gap check (26 December, 560 tuned runs, branch `gap-check`, plan `GAP.md` committed before the runs, [summary](results/gap/summary_step1.txt)).** A follow-up planned after the negative
Reddit results; it does not replace them. Gap = plain training on source + labelled target half, minus source only. Score ratio >= 2, at most 5 pairs per post, intervals over the 6 targets.

| Training data | Gap, ratio >= 2 (main) | Gap, all ratios |
|---|---|---|
| broad: 5 subreddits | +0.68 [-0.19, +1.56] | +0.81 [+0.21, +1.41] |
| narrow: 1 subreddit | +2.87 [+1.82, +3.92] | +2.84 [+1.81, +3.87] |

So our Reddit tests, all with 5 subreddits, had little to gain, and near-tied votes do not explain it. In the narrow setting there is something to gain. Step 2 is below.
HH-RLHF: gaps of about 12 points, but the source model is below 50% on the target (38.4% and 41.7%), so the preferences conflict.
Checks: every planned run once, one GPU, numbers recomputed separately; the trainer matches the older one and a slow direct version.

**Step 2, narrow training with unseen judges (26 December, 480 tuned runs, branch `gap-check`, [summary](results/gap/summary_step2.txt)).** The comparison `tgp_unseen` - plain training and the claim rules were committed after the runs had
started, but before any result was opened.

| Narrow (1 training subreddit), 6 targets | Difference | Prediction |
|---|---|---|
| TGP with 8 unseen judges - random | +1.01 [-0.53, +2.54] | failed |
| **corrected TGP - random** | **+0.99 [+0.42, +1.56]** | held |
| TGP with 8 unseen judges - training on the judge pairs | -0.74 [-1.76, +0.28] | held |
| broad: corrected TGP - random | -0.39 [-1.18, +0.40] | held |
| corrected TGP - plain training | +0.63 [+0.06, +1.19] | - |
| corrected TGP - random weights with the same mild rule | +0.55 [-0.17, +1.27] | - |
| corrected TGP - training on the judge pairs | -0.75 [-1.08, -0.42] | - |

First clear gain of a usable weighting method. By the fixed rule we do not credit the judge, because the milder weights may explain it; the data do not separate the two. Training on the judge pairs is better in all 6 targets.

**Why TGP falls below random on broad Reddit (replay of 90 finished Job C runs, all accuracies reproduced exactly, [output](results/gap/why.txt)).** All three predictions held: lower source-validation accuracy (-1.99 [-2.22, -1.77]), lower loss on
the judge pairs (-0.026 [-0.042, -0.010]), further from the plainly trained model (1.04 against 0.34). On other pairs of the same judge subreddits its loss is higher (+0.014 [+0.010, +0.017]): **TGP overfits its judge**. Consistent with the
hypothesis, not proof that it causes the loss.

**Lambda 30 and 100 on PACS (120 runs, plan `LAMBDA_EXT.md` in `gap-check`, [summary](results/lambda_ext/summary.txt)).** Added because the share was still rising at lambda 10. Perfect - random +5.90 [+3.62, +8.18] and +6.47 [+4.45, +8.48]; share 26% [16, 35] and
28% [20, 35]. No average share is above one third, but the intervals include it, so the paper now says "at most 28% (intervals up to 35%)". The rule's literal outcome is "still rising", by 0.2 percentage points, which is noise.

**Code and theory recheck (26 December).** No bug found that explains the failures. Two untested mismatches on images: the judge's domain is also in the ordinary cross-entropy batch, and the score assumes plain gradient steps while training uses AdamW.
