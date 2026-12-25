> **Everything on this page is finished or dropped. The current experiment is in [EMPIRICAL_STUDY.md](EMPIRICAL_STUDY.md).**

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
| 1 | Hashir (done, ran locally) |
| 2 | Hashir Afif (done) |
| 3 | Haseeb Ullah Khan (done) |
| 4 | Haseeb Ullah Khan (done) |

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

---

# Office-Home (second dataset): DROPPED on 25 Dec, please do not run shards 2-4

**The PACS grid is complete** (96 runs; see `docs/results/finetune_final_summary.md`). We are adding
**Office-Home** (65 classes; domains Art, Clipart, Product, Real World) to test whether the conclusions
hold beyond PACS. Grid: 5 core methods (ERM, TGP, SupCon-hard, L2RW, TGP-shuffled) x 4 held-out domains
x 3 seeds = **60 runs, 12 per shard**, ~4 h per shard on a T4. Same fine-tuning settings as PACS
(`configs/finetune_configs.json`, not re-tuned).

| Office-Home shard | Person |
|---|---|
| 0 | Hashir (done: ERM) |
| 1 | Hashir (done: TGP) |
| 2 | |
| 3 | |
| 4 | |

Claim a shard by putting your name in the table (pull, edit, push). Same setup as above (GPU T4, Internet
on, `GITHUB_TOKEN` secret), then one cell:

```python
SHARD = 2            # <-- 2, 3 or 4
from kaggle_secrets import UserSecretsClient
token = UserSecretsClient().get_secret("GITHUB_TOKEN")
!git clone -q https://{token}@github.com/Hashir-afif/ATML-project.git repo
%cd repo
!pip install -q -r requirements.txt
!python scripts/prepare_images.py --dataset officehome     # downloads Office-Home (~1.2 GB), ~5 min
!python -m pytest tests -q
!python -u scripts/finetune_sweep.py --dataset officehome --methods erm tgp supcon_hard l2rw tgp_shuffled --configs configs/finetune_configs.json --seeds 0 1 2 --shard $SHARD --num_shards 5
!python scripts/zip_shard.py --dataset officehome --methods erm tgp supcon_hard l2rw tgp_shuffled --seeds 0 1 2 --shard $SHARD --name officehome_shard --out /kaggle/working/officehome_shard_$SHARD.zip
```

The last line refuses to write the zip if any run is missing. Return it exactly like the PACS shards:
push `officehome_shard_<N>.zip` to **`docs/results/`** (git pull first, commit only your file).

---

# CORRECTED fine-tuned comparison (code-review fixes): 96 runs, 5 shards (COMPLETE, 25 Dec)

A code review found six problems in the original pipeline (see `docs/EXPERIMENT_LOG.md`, 2026-12-24). The fixed
code is on the **`probe-and-loss-fixes` branch**. This grid reruns the fine-tuned PACS comparison with the fixes on
(held-out probe images, same batches for every method, corrected SupCon denominator) plus an EMA of the weights and
a saved final model per run. 6 methods (ERM, SupCon, SupCon-hard, L2RW, TGP, TGP-shuffled) x 4 domains x 3 seeds
= 72 core runs, plus 24 runs of gated TGP and gated TGP-shuffled (fixes problems 5-6). Each shard runs its core runs
first and the gated runs last. Lambdas are the ones already chosen for fine-tuning.
Shards: 20 / 19 / 19 / 19 / 19 runs, ~4.5 h each on a T4.

| Corrected shard | Person |
|---|---|
| 0 | Hashir (Kaggle) - done, verified |
| 1 | Hashir (Kaggle) - done, verified |
| 2 | Hashir (Kaggle) - done, verified, used; Hyder also ran it - identical (19/19) |
| 3 | Hashir (Kaggle) - done, verified |
| 4 | Bilal (Kaggle) - done, verified |

Claim a shard (pull, edit this table, push). Same Kaggle setup as above (GPU T4, Internet on, `GITHUB_TOKEN`).
One cell:

```python
SHARD = 0            # <-- 0..4
from kaggle_secrets import UserSecretsClient
token = UserSecretsClient().get_secret("GITHUB_TOKEN")
!git clone -q -b probe-and-loss-fixes https://{token}@github.com/Hashir-afif/ATML-project.git repo
%cd repo
!pip install -q -r requirements.txt
!python scripts/prepare_images.py                 # PACS, ~2 min
!python -m pytest tests -q                        # must say 7 passed
!python -u scripts/run_fixes.py finetune --shard {SHARD}/5
import zipfile, glob, os
res = [p for p in glob.glob("results/fixes/finetune/**/*", recursive=True) if os.path.isfile(p)]
with zipfile.ZipFile(f"/kaggle/working/fixes_finetune_shard_{SHARD}.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in res:
        if not p.endswith("model.pt"): z.write(p)
with zipfile.ZipFile(f"/kaggle/working/fixes_models_shard_{SHARD}.zip", "w") as z:
    for p in res:
        if p.endswith("model.pt"): z.write(p)
print(sum(p.endswith("result.json") for p in res), "runs finished")   # should be 20 or 19
```

**Return:** push only `fixes_finetune_shard_<N>.zip` (small) to `docs/results/fixes/` **on the
`probe-and-loss-fixes` branch** (`git checkout probe-and-loss-fixes; git pull; ...`). Leave
`fixes_models_shard_<N>.zip` (~700 MB) in the notebook's Output; Hashir downloads it only if needed.
If a session dies, re-run the cell: finished runs are skipped only if their files are restored first.
