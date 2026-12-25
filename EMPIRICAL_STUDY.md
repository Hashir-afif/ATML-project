# The empirical study: start here

This branch has everything you need to understand and run the next experiment. You need about 10 minutes of setup; the run
itself takes about 2 hours on Kaggle and needs no attention.

**Only here to run a shard?** Go to [How to run your shard](#how-to-run-your-shard).

## What we are asking now

We started with our own method, TGP, and hoped it would beat simpler ones. It doesn't, clearly, in any fair comparison so far.
So the project is now a study of a wider question, with TGP as the main example:

> **When does gradient-based data weighting help on an unseen domain, and why does it fail?**

**Reminder of TGP.** We train on three PACS styles (say photo, cartoon, sketch) and test on the fourth (art). Pairs of images of the
same class from two styles are pulled together. TGP gives each pair a weight: a third style acts as a *judge*, and pairs that
should also help the judge's style count more. **TGP-shuffled** uses the same weights but hands them to random pairs. If TGP
really picks good pairs, it must beat TGP-shuffled. **ERM** is plain training without any pairs.

## What we know so far

All numbers are target accuracy in %. Brackets are 95% intervals; one that includes 0 means "no clear difference".

| Finding | Evidence |
|---|---|
| Six bugs in our first pipeline are fixed, and TGP still doesn't win | Frozen model, 10 seeds: all 10 methods within 0.5 points |
| That comparison could hardly show a difference | Tuning chose a pair-loss strength (lambda) of 0.03, where the pair loss is almost off |
| Choosing pairs well *can* matter | At lambda 1, perfect weights beat random ones by 3.2 [1.6, 4.8]. They use the target's labels |
| TGP doesn't get that gain | At lambda 1 it is 1.3 [0.4, 2.3] points *below* random weights |
| TGP's judge agrees only weakly with what really helps the target | Rank correlation about 0.2; feature distance about 0 |
| TGP can't spot wrong pairs | AUROC 0.51-0.55 (0.5 is chance); feature distance reaches 0.85-0.94 |
| With full fine-tuning TGP came first, but we can't trust it yet | TGP 82.9, TGP-shuffled 82.1, ERM 81.5; 3 seeds, every interval includes 0 |

## The experiments that finish the study

| | Experiment | Question | Who |
|---|---|---|---|
| **A** | **`confirm`: ERM, TGP and TGP-shuffled with full fine-tuning on five new seeds (60 runs)** | Was TGP's first place real or luck? | **You, on Kaggle** |
| B | `dial`: target-label control, signal-quality dial, TGP against its shuffled version, all at lambda 1 (220 short runs) | Why does TGP fail? | Hashir's laptop, tonight |
| C | `ft_oracle`: perfect against random weights with full fine-tuning (24 runs) | Does good weighting still matter there? | Hashir's laptop, running |
| D | Office-Home with frozen features (280 short runs), see [OFFICE_HOME.md](OFFICE_HOME.md) | Does the PACS finding hold on a second dataset? | One Kaggle account, on the `office-home` branch |

**Please don't run B yourself.** It needs one exact feature file that isn't in the repo. Rebuilding it gives a slightly different
file on every machine, because it contains random image crops. Experiment A has no such problem.

### Why new seeds, and how we will judge them (fixed in advance)

Seeds 0-2 are what made us curious about TGP, so they can't also prove it. We use seeds 3-7 only and make two comparisons:

- **TGP - ERM:** does TGP help at all?
- **TGP - TGP-shuffled:** does it matter *which* pairs get the weight?

We claim a win only if TGP beats both and both 95% intervals are above 0. If it beats ERM only, the pair loss may help but the choice of pairs
isn't shown to matter. If neither is clear, we report that. Nobody adds seeds, drops runs or changes settings after seeing results.

### What experiment B will tell us

- **Target-label control (`erm_target`).** Perfect weights use target labels. If training on those labels directly does as well, the
  3-point gain may be mostly label leakage, not good weighting.
- **Signal-quality dial (`mix0.1` to `mix0.7`).** We blur the perfect signal step by step. If a signal as weak as TGP's still helps, TGP's judge
  isn't just weak but points the wrong way. If it doesn't help, the signal is simply too weak.

## How to run your shard

### 1. Claim a shard

Put your name in this table (edit it on GitHub, on the `empirical-study` branch):

| Shard | Person | Status |
|---|---|---|
| 0 | | |
| 1 | | |
| 2 | | |
| 3 | | |
| 4 | | |

Each shard has 12 runs, about 2 hours on "T4 x2" (4 hours on a single T4). Kaggle's weekly 30 GPU-hours reset on
**Saturday 26 December at 05:00**. All runs must be finished by the **evening of 27 December**.

### 2. Give Kaggle access to the repo (skip this if you did it for an earlier shard)

1. On GitHub: Settings -> Developer settings -> Personal access tokens -> **Tokens (classic)** -> Generate new token. Tick **`repo`**, let it
   expire after 7 days. (Fine-grained tokens usually don't list a repo that belongs to somebody else's account.)
2. On Kaggle: open a new notebook -> Add-ons -> Secrets -> add a secret called `GITHUB_TOKEN` with that token and tick it for the
   notebook. Never paste the token into a cell or a chat.

### 3. Notebook settings

**Accelerator: GPU T4 x2. Internet: On.** Please don't use a P100: results differ slightly between GPU types.

### 4. Paste this one cell and set your shard number

```python
SHARD = 0   # <-- your number from the table, 0 to 4

import os, subprocess
from kaggle_secrets import UserSecretsClient
token = UserSecretsClient().get_secret("GITHUB_TOKEN")
if not os.path.isdir("/tmp/repo"):
    subprocess.run(["git", "clone", "-q", "-b", "empirical-study", f"https://{token}@github.com/Hashir-afif/ATML-project.git", "/tmp/repo"], check=True)
!python -u /tmp/repo/kaggle/run_confirm.py --shard {SHARD}
```

Then click **Save Version -> Save & Run All (Commit)**. You can close the tab. The cell installs everything, downloads PACS, runs the
tests (it must say **9 passed**), trains, checks the results and writes the zip.

### 5. Send the result back

The log must end with **`COMPLETE`**. Download `confirm_shard_<N>.zip` from the notebook's Output (a few hundred KB) and either send it to Hashir, or
push it:

```bash
git checkout empirical-study && git pull
cp ~/Downloads/confirm_shard_<N>.zip docs/results/fixes/
git add docs/results/fixes/confirm_shard_<N>.zip && git commit -m "Add confirm shard <N>" && git push
```

**Only the zip is needed. You don't have to save or upload any models this time.** The zip holds every accuracy over training, the
settings and TGP's diagnostics, and the averaged-weights (EMA) accuracy is measured during the run. We already have the saved models
we need from the earlier seeds. Download the zip soon after the run, and don't delete the notebook version until Hashir confirms the zip is fine.

### If something goes wrong

| You see | Do this |
|---|---|
| `No GPU` | Settings -> Accelerator -> GPU T4 x2 |
| `Authentication failed` or `Repository not found` | The token is wrong, expired, or not ticked for this notebook (step 2) |
| A test fails | Stop and send Hashir the output. Don't skip the tests |
| `INCOMPLETE` | In the same open session, run the cell again: finished runs are skipped. Otherwise send Hashir the partial zip |
| It looks stuck | A run takes 14 to 21 minutes. Progress is in `confirm_shard_<N>_gpu0.log` and `_gpu1.log` |

## After all shards are in

```bash
python scripts/merge_confirm.py     # checks every zip against its run list and settings, unpacks it, prints the table
```

## Where things are

| Path | What |
|---|---|
| [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md) | Every run, result and decision, in order |
| `docs/results/fixes/` | Result tables and the zips from each shard |
| `tgp/train.py` | All methods and the training loop. The list at the top explains each method |
| `tgp/utility.py`, `tgp/losses.py` | How TGP scores and weights pairs |
| `scripts/run_fixes.py` | Defines every corrected experiment (`confirm`, `dial`, `ft_oracle`, ...). Add `--dry` to count runs, `--summary` for tables |
| `kaggle/run_confirm.py` | What the notebook cell starts |
| [KAGGLE.md](KAGGLE.md) | Instructions for the earlier grids. They are finished |
