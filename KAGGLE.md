# Running the fine-tuned grid across 5 Kaggle accounts

The frozen-backbone experiments and **all seed-0 fine-tuned runs** are done locally (see
[docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md)). What is left is **seeds 1 and 2** of the fine-tuned
ResNet-18 grid: 8 methods x 4 held-out domains x 2 seeds = **64 runs**, ~11-17 min each on a T4, so
**~3.5 GPU-hours per person** when split 5 ways (12-13 runs each).

Each run uses the fine-tuning hyperparameters chosen on source validation in
`configs/finetune_configs.json` (lambda re-checked for fine-tuning, Runs 6-7 in the log). Only start
after Hashir confirms that file is final. **It is final as of 2026-12-08: start whenever you are set up.**

## One-time setup

1. **Repo owner** (Hashir): add the other 4 as collaborators on
   https://github.com/Hashir-afif/ATML-project (Settings -> Collaborators). The repo is private.
2. **Everyone**: create a GitHub token so Kaggle can clone the private repo:
   GitHub -> Settings -> Developer settings -> Personal access tokens -> Fine-grained ->
   repository access: only `Hashir-afif/ATML-project`, permission **Contents: Read-only**.
3. **Everyone**: in Kaggle, open a new notebook -> **Add-ons -> Secrets** -> add a secret named
   `GITHUB_TOKEN` with that token, and tick it for the notebook. Never paste the token into a cell.
4. Notebook settings: **Accelerator: GPU T4 x1** (or P100), **Internet: On**.

## Each teammate: one cell, your shard number

| Shard | Person |
|---|---|
| 0 | mbh2006 (done) |
| 1 | Hashir (running locally, night of Dec 23) |
| 2 | Hashir Afif (done) |
| 3 | Haseeb Ullah Khan |
| 4 | Haseeb Ullah Khan |

```python
SHARD = 0            # <-- your number from the table, 0..4

from kaggle_secrets import UserSecretsClient
token = UserSecretsClient().get_secret("GITHUB_TOKEN")
!git clone -q https://{token}@github.com/Hashir-afif/ATML-project.git repo
%cd repo
!pip install -q -r requirements.txt
!python scripts/prepare_images.py          # downloads PACS (~2 min), same train/val split as ours
!python -m pytest tests -q
!python -u scripts/finetune_sweep.py --configs configs/finetune_configs.json --seeds 1 2 --shard $SHARD --num_shards 5
!zip -qr /kaggle/working/finetune_shard_$SHARD.zip results/
```

## Returning your results (push to GitHub)

When it finishes, download `finetune_shard_<N>.zip` from the notebook's **Output** tab and push it to
**`docs/results/`** (same as shard 0):

```bash
git pull                                              # others push to main too
cp ~/Downloads/finetune_shard_<N>.zip docs/results/   # the zip exactly as Kaggle made it
git add docs/results/finetune_shard_<N>.zip           # optionally also finetune_shard_<N>_summary.txt
git commit -m "Add fine-tuning shard <N> results"
git push
```

- The zip must contain `results/finetune_resnet18/<method>/<target>/seed<k>/result.json` paths
  (that's what the notebook cell produces). Check it has 12-13 `result.json` files.
- **Don't push the top-level `results/` folder** (it's gitignored on purpose); the zip is the hand-off.
- Only commit your own files.

**If the session dies** (Kaggle stops sessions after 12 h, or if you close the tab on an interactive
session): re-run the cell. Runs are skipped only if their `result.json` exists in this session, so to
avoid redoing finished runs, first upload your earlier zip as a Kaggle dataset and unzip it into
`repo/results/` before the sweep lines. Use **Save Version -> Save & Run All (commit)** to run in the
background without keeping the browser open.

## Merging (Hashir, locally)

Extract every `docs/results/finetune_shard_*.zip` at the repo root (it unpacks into `results/`). Run paths never collide
(`results/finetune_resnet18/<method>/<target>/seed<k>/`), so the local seed-0 runs and everyone's
seed-1/2 shards sit side by side. Then:

```bash
python scripts/aggregate.py --results results/finetune_resnet18
```
