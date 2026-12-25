# Transfer-Guided Hard Positive Learning for Domain Generalization

ATML project (LUMS). Proposal: [ATML_Option_2_Transfer_Guided_Positives.pdf](ATML_Option_2_Transfer_Guided_Positives.pdf).

**Start here:** [EMPIRICAL_STUDY.md](EMPIRICAL_STUDY.md) explains where the project stands and how to run the current experiment.
[docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md) records every run, result and decision so far.

**Question:** when weighting hard cross-domain positive pairs for contrastive alignment, is
a *transfer* signal (does aligning this pair help classification on a different source
domain?) better than feature distance alone?

## Method (TGP)

Each training step the three source domains rotate roles: domains **A, B** supply
cross-domain same-class candidate pairs (the `max_pairs` hardest by cosine similarity), and
domain **C** supplies a labeled probe batch. For each pair `p`, with gradients taken only
over the shared feature adapter `θ`:

```
u_p = < ∇θ ℓ_p(contrastive) , ∇θ L_probe(classification) >
```

`u_p > 0` means a step that aligns the pair is expected to reduce the probe loss.
Weights are bounded and detached: the positive part of `u` is normalised to unit mean,
clipped at `clip`, mixed with a uniform `floor`, and renormalised to mean 1
([losses.py](tgp/losses.py) `bounded_weights`). Loss = CE(A∪B∪C) + λ · weighted SupCon(A∪B pairs).

All `u_p` are computed at once with one forward-mode JVP (directional derivative of the
pair-loss vector along the probe gradient), which is exactly equal to per-pair gradient dot
products ([utility.py](tgp/utility.py); verified in [tests/test_utility.py](tests/test_utility.py)).

## Setup

- ImageNet-pretrained ResNet-18, **frozen**; pooled 512-d features cached once
  (1 clean view + V augmented views per image). Trainable: adapter + classifier + heads.
- PACS (from the Hugging Face mirror `flwrlabs/pacs`), each domain split 80/20 train/val.
- Leave-one-domain-out (4 folds). Model selection = **source-domain val split only**;
  the reported number is target accuracy at the best source-val checkpoint.
- All methods see identical batches (B per source domain per step, same role rotation).

| method | contrastive term |
|---|---|
| `erm` | none |
| `supcon` | uniform weights on the hard A–B pairs |
| `supcon_hard` | hardness weights (1 − cos sim), same bounding |
| `pcl` | proxy-based contrastive loss (Yao et al. 2022) |
| `tgp` | transfer-utility weights, probe = domain C |
| `tgp_shuffled` | ablation: TGP weights permuted across pairs |
| `tgp_samedomain` | ablation: probe from domain A (disjoint samples) |
| `l2rw` | baseline: pair-level Learning to Reweight, mixed all-source probe, relu/mean weights |

## Usage

```bash
python -m venv .venv && .venv/Scripts/activate        # Windows (source .venv/bin/activate on Linux)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

python -m pytest tests -q                              # gradient-utility correctness
python scripts/prepare_pacs.py --views 10              # download PACS + cache features
python -m tgp.train --method tgp --target sketch --seed 0
python scripts/run_sweep.py                            # all methods x 4 folds x 3 seeds
python scripts/aggregate.py                            # table: per-domain, mean, worst, std, overhead
```

Hyperparameter variants: `python scripts/run_sweep.py --methods tgp --seeds 0 --extra --lam 1.0 --tag lam1`
(select using the `best_val` metric: `python scripts/aggregate.py --metric best_val`).

**Full experiment in one go (overnight, ~2-3 h on one GPU):** double-click `run_overnight.bat`
(or `python -u scripts/overnight.py`). It tunes λ / probe size / floor / clip on source val,
runs the final 7-method × 4-fold × 3-seed comparison into `results/final/`, and writes
`results/final/summary.txt`. Resumable: re-running skips finished runs. Log: `overnight.log`.

**Team of 5, splitting the sweep across Kaggle accounts:** see [KAGGLE.md](KAGGLE.md).
`finetune_sweep.py` / `run_sweep.py` with `--shard i --num_shards 5` partition the runs into 5 disjoint chunks
that merge with no filename collisions.

Outputs per run in `results/<method>/<target>/seed<k>/`: `result.json` (config, val/test
curves, timing, diagnostic summary) and, for TGP variants, `diag.npz` (per-pair similarity,
utility, weight, class).

## Fine-tuned backbone

`python scripts/prepare_images.py` builds `data/pacs_images.pt` (same split). Then
`python -m tgp.train --method tgp --target sketch --backbone resnet18` trains ResNet-18 end to end
(frozen BatchNorm, AMP, GPU-side augmentation, backbone lr 5e-5). TGP's utility is still computed
on the adapter only, with backbone features held fixed. `scripts/finetune_sweep.py` runs the
grid with the frozen-stage settings and supports `--shard` (see [KAGGLE.md](KAGGLE.md)).

## Analysis

- `scripts/oracle_study.py`: how well source-probe utility, hardness, the cosine form, the
  same-domain probe and the mixed (L2RW) probe predict each pair's utility on the held-out target
  (analysis only). Output: `results/oracle/summary.txt`.
- `scripts/utility_noise.py`: reproducibility of the utility score vs probe batch size.

## Not yet done

- Remaining 76 runs of the fine-tuned grid (Kaggle, see [KAGGLE.md](KAGGLE.md)).
- Probe aggregation / scoring-frequency variants (`--score_every`).
- (Dropped: a cosine-form TGP variant. The oracle study showed no gain over the dot product.)
