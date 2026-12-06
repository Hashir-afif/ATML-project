# Running the fine-tuned grid across 5 Kaggle accounts

The frozen-backbone experiments and the seed-0 fine-tune pilot are already done locally. What is
left is the fine-tuned ResNet-18 grid: 8 methods x 4 held-out domains x 3 seeds, minus the 20 pilot
runs = **76 runs**, ~16 min each on a T4, so **~4 GPU-hours per person** when split 5 ways.

Each run uses the hyperparameters chosen on source validation in `configs/selected_configs.json`.
Only start once the team agrees that file is final (pull the repo again if it changes).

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
| 0 | |
| 1 | |
| 2 | |
| 3 | |
| 4 | |

```python
SHARD = 0            # <-- your number from the table, 0..4

from kaggle_secrets import UserSecretsClient
token = UserSecretsClient().get_secret("GITHUB_TOKEN")
!git clone -q https://{token}@github.com/Hashir-afif/ATML-project.git repo
%cd repo
!pip install -q -r requirements.txt
!python scripts/prepare_images.py          # downloads PACS (~2 min), same train/val split as ours
!python -m pytest tests -q
# seeds 1-2 for every method, plus seed 0 for the three methods the pilot did not run
!python -u scripts/finetune_sweep.py --configs configs/selected_configs.json --seeds 1 2 --shard $SHARD --num_shards 5
!python -u scripts/finetune_sweep.py --configs configs/selected_configs.json --seeds 0 --methods supcon pcl tgp_samedomain --shard $SHARD --num_shards 5
!zip -qr /kaggle/working/finetune_shard_$SHARD.zip results/
```

When it finishes, download `finetune_shard_<n>.zip` from the notebook's **Output** tab and send it to
Hashir (or upload it to the shared drive).

**If the session dies** (Kaggle stops sessions after 12 h, or if you close the tab on an interactive
session): re-run the cell. Runs are skipped only if their `result.json` exists in this session, so to
avoid redoing finished runs, first upload your earlier zip as a Kaggle dataset and unzip it into
`repo/results/` before the sweep lines. Use **Save Version -> Save & Run All (commit)** to run in the
background without keeping the browser open.

## Merging (Hashir, locally)

Unzip every `finetune_shard_*.zip` into the repo's `results/` folder. Run paths never collide
(`results/finetune_resnet18/<method>/<target>/seed<k>/`), so the pilot's seed-0 runs and everyone's
shards sit side by side. Then:

```bash
python scripts/aggregate.py --results results/finetune_resnet18
```
