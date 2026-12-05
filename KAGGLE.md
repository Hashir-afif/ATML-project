# Running the sweep across 5 Kaggle accounts

The full sweep is 7 methods x 4 target domains x 3 seeds = 84 independent training
runs, each a few minutes on a GPU. `scripts/run_sweep.py --shard i --num_shards 5`
splits those 84 runs round-robin into 5 roughly-equal, disjoint chunks (~17 each), so
five people can each run one shard on their own Kaggle account in parallel and the
results merge with zero name collisions (`results/<method>/<target>/seed<k>/`).

## One-time setup (whoever sets this up first)

1. Push this repo to GitHub (can be a private repo — add the other 4 as collaborators,
   or make it public).
2. Build the feature cache once and share it, so the other 4 people don't each
   re-download PACS and re-run ResNet-18 (~3 min, but no reason to repeat it 5x):
   - Run `python scripts/prepare_pacs.py --views 10` once (already done locally:
     `data/pacs_resnet18_feats.pt`, ~110MB).
   - Upload that one file as a **Kaggle Dataset** (kaggle.com -> New Dataset), e.g.
     named `pacs-resnet18-feats`, and share/make it accessible to the team (private
     datasets can be shared with specific Kaggle usernames).

## Each teammate (5 people, shard index 0-4)

1. New Kaggle Notebook -> Settings -> **Accelerator: GPU T4 x1** (or P100) -> Internet: On.
2. Add the shared dataset as a notebook input: **+ Add Input** -> search the dataset
   from step 2 above (e.g. `pacs-resnet18-feats`).
3. Paste into a cell, replacing `SHARD` with your assigned number (0, 1, 2, 3, or 4)
   and `REPO_URL` with the GitHub URL from step 1:

   ```python
   SHARD = 0            # <-- each person uses a different number, 0..4
   REPO_URL = "https://github.com/<user>/<repo>.git"

   !git clone $REPO_URL repo
   %cd repo
   !pip install -q -r requirements.txt
   !mkdir -p data
   # the dataset is mounted read-only; copy the cached features into the repo's data/ dir
   !cp /kaggle/input/pacs-resnet18-feats/pacs_resnet18_feats.pt data/

   !python -m pytest tests -q                                   # sanity check (~10s)
   !python scripts/run_sweep.py --shard $SHARD --num_shards 5    # ~15-25 min on a T4

   !zip -r results_shard_$SHARD.zip results/
   ```

4. Download `results_shard_SHARD.zip` from the notebook's Output tab and send it to
   whoever is aggregating (or commit it — the zip is small, a few MB of JSON).

## Merging and reporting

Whoever aggregates: unzip every `results_shard_*.zip` into the **same** `results/`
directory at the repo root (paths never collide, since each run's directory is
`results/<method>/<target>/seed<k>/`), then:

```bash
python scripts/aggregate.py
```

This prints the mean/worst-domain accuracy table (ERM, SupCon, hardness-weighted
SupCon, PCL, TGP, and the two TGP ablations), seed std, and scoring overhead — the
table the proposal's Evaluation section asks for.

## If you'd rather split by something other than shard index

`run_sweep.py` also takes `--methods`, `--targets`, `--seeds` directly, e.g. one
person could instead own one target domain end-to-end:

```bash
python scripts/run_sweep.py --targets sketch     # all 7 methods x 3 seeds, sketch only
```

Either split is fine as long as the 84 runs are partitioned without overlap — `--shard`
is just the least error-prone way to do that for 5 people.

## Fine-tuned backbone runs (the main compute; use this split)

Fine-tuning trains ResNet-18 end to end on images (DomainBed protocol, 5000 steps), so each run
is ~12-20 min on a GPU instead of ~30 s. The full grid is 8 methods x 4 folds x 3 seeds = 96 runs,
roughly 25 GPU-hours, so ~5 h per person when split 5 ways.

Hyperparameters are not re-tuned for fine-tuning: every method reuses the settings chosen on source
validation in the frozen stage (`configs/selected_configs.json`, committed to the repo).

Each teammate, in a Kaggle notebook (GPU T4 or P100, Internet on):

```python
SHARD = 0            # <-- 0..4, different for each person
REPO_URL = "https://github.com/<user>/<repo>.git"

!git clone $REPO_URL repo
%cd repo
!pip install -q -r requirements.txt
!python scripts/prepare_images.py          # downloads PACS, builds data/pacs_images.pt (~2 min, same split)
!python -m pytest tests -q
!python -u scripts/finetune_sweep.py --configs configs/selected_configs.json --shard $SHARD --num_shards 5
!zip -r finetune_shard_$SHARD.zip results/
```

Kaggle sessions stop after 12 h, and the sweep resumes from finished runs. If a session dies,
re-run the same cell; it skips every run that already has a `result.json`, as long as you first
restore the earlier results (upload the previous zip as a dataset and unzip it into `results/`).

Merge by unzipping every shard into one `results/`, then:

```bash
python scripts/aggregate.py --results results/finetune_resnet18
```
