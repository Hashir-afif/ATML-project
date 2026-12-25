# Theory tests: instructions

**Goal:** find out *why* TGP did worse than random pair weights at lambda 1 (-1.31 points, 95% interval -2.26 to -0.35, seeds 0-2),
and check two predictions of our theory on real PACS features.

The theory, with proofs, is in [docs/theory/tgp_theory.pdf](docs/theory/tgp_theory.pdf). You can run everything here without reading it.

**Our guess:** late in training the judge's signal fades into noise. The theory proves that a noisy judge does not act like random weights:
on average it favours pairs with *large gradients*. These runs test whether that is what hurts TGP. It may well be wrong.

## 1. Set up

```
git clone https://github.com/Hashir-afif/ATML-project.git
cd ATML-project
git checkout theory-tests
```

The repository is private, so git needs your GitHub login. On **Kaggle**, skip to [On Kaggle instead](#on-kaggle-instead).

**Install** (NVIDIA GPU; we use Python 3.14):

```
python -m venv .venv
.venv\Scripts\activate                 # Windows. On Linux: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

**Features file**, `data/pacs_resnet18_feats.pt` (108 MB, not in the repository). Either:

- **ask Hashir for the original file** and put it in `data/`. This is better, because the earlier results used it; or
- **build it**: `python scripts/prepare_pacs.py --views 10`. This downloads PACS and computes the features.

A file you build is slightly different from the original, because its random image crops are not seeded. That is fine for these tests, which only
compare runs with each other. But **use one and the same file for everything**: don't rebuild or swap it halfway, and tell us which one you used.
The original has SHA-256 `873154e352867f8c...`; check with `certutil -hashfile data\pacs_resnet18_feats.pt SHA256` (Linux: `sha256sum`).

Everything uses the frozen ResNet-18 features. No images and no fine-tuning are needed.

Check that it works:

```
python -m pytest tests
python scripts/run_theory.py --dry
```

The tests should say `12 passed`, and the last command `140 runs in this shard, 140 still to do`.

### On Kaggle instead

Notebook settings: **GPU T4 x2, Internet On**. You need the `GITHUB_TOKEN` secret; how to make it is in [EMPIRICAL_STUDY.md](EMPIRICAL_STUDY.md), step 2.
Paste this one cell, then **Save Version -> Save & Run All (Commit)**. It does everything below, including Tests A and B, with one process per GPU.

```python
import os, subprocess
from kaggle_secrets import UserSecretsClient
token = UserSecretsClient().get_secret("GITHUB_TOKEN")
if not os.path.isdir("/tmp/repo"):
    subprocess.run(["git", "clone", "-q", "-b", "theory-tests", f"https://{token}@github.com/Hashir-afif/ATML-project.git", "/tmp/repo"], check=True)
%cd /tmp/repo
!pip install -q -r requirements.txt
!test -f data/pacs_resnet18_feats.pt || python scripts/prepare_pacs.py --views 10
!python -m pytest tests -q
!mkdir -p /kaggle/working/theory
W = "/kaggle/working/theory"
!CUDA_VISIBLE_DEVICES=0 python -u scripts/run_theory.py --base {W}/weights --shard 0/2 > {W}/gpu0.log 2>&1 & CUDA_VISIBLE_DEVICES=1 python -u scripts/run_theory.py --base {W}/weights --shard 1/2 > {W}/gpu1.log 2>&1 & wait
!python scripts/run_theory.py --base {W}/weights --summary | tee {W}/run_theory.txt
!python -u scripts/theory_checks.py --out {W}/checks.csv 2>&1 | tee {W}/theory_checks.txt
```

Download `run_theory.txt`, `theory_checks.txt` and `checks.csv` from the notebook's Output.

## 2. Test A: does gradient size explain it? (main test)

```
python scripts/run_theory.py --time
python scripts/run_theory.py
```

The first command times one run of the slowest variant and prints an upper estimate. On a laptop RTX 4060, expect about 3 hours in total, plus
some time for logging. You can stop at any point and run the second command again: finished runs are skipped.

- Run everything on **one type of GPU**. The same run gives different results on different GPU types.
- To split it over two processes, add `--shard 0/2` to one and `--shard 1/2` to the other.
- To print the tables again: `python scripts/run_theory.py --summary`

| Name | What it does |
|---|---|
| `random_weights` | pair weights are random |
| `tgp` | our method |
| `tgp_shuffled` | TGP's weights, assigned to random pairs |
| `noise_judge` | TGP with a judge that contains no information at all |
| `tgp_unit` | TGP with each utility divided by the pair's gradient size |
| `noise_judge_unit` | both changes together |
| `erm` | no pair loss |

### How to read it

| What you see | What it means |
|---|---|
| `tgp` below `random_weights` (comparison 1) | The original finding holds on new seeds |
| Interval of comparison 1 includes 0 | The original finding was not confirmed. The rest of the table then explains little |
| `noise_judge` below `random_weights` (2) | A judge without information is harmful by itself. Supports our guess |
| `tgp_unit` above `tgp` (3) and level with `random_weights` (4) | Removing gradient size fixes the problem: we have the cause and a fix |
| 1 is negative, but 2 and 3 are near 0 | **Our guess is wrong.** The judge misleads TGP in some other way. This is a useful result |

The summary also shows how much each method's weights lean towards large gradients, over the course of training (1 = not at all).
Compare `tgp` with `noise_judge` and `random_weights`, not with a fixed number. If `noise_judge` stays close to 1, pair gradients are all about
the same size and our guess cannot explain much.

## 3. Test B: do the theorems hold on real features?

Time a small part first, then run it all:

```
python scripts/theory_checks.py --targets sketch --seeds 10 --out results/theory/checks_trial.csv
python scripts/theory_checks.py > docs/results/theory/theory_checks.txt
```

Create the folder `docs/results/theory` first. The second command writes its table to that file, because it can't be printed again later.

The full run is 12 times the first one. This script does not resume, so let it finish.

| Column | Prediction |
|---|---|
| `cancel` | For `erm`, falls during training: the three source domains' gradients increasingly cancel out |
| `grad_F` and `judge_gap` | For the `mixed` rows, `grad_F` ends up below `judge_gap`. The theorem is exact only where training has fully settled, so treat this as approximate |
| `agree` | `mixed_lam0.03` agrees with ERM at least as often as a second ERM seed does (`erm_other_seed`) |

If `mixed_lam1.0` agrees with ERM much less than `erm_other_seed` does, then the theorem says little about real training at strong lambda. Report that too.

## 4. Send back

1. The tables of both scripts, as text files. For Test A: `python scripts/run_theory.py --summary > docs/results/theory/run_theory.txt`
2. `results/theory/checks.csv`. Copy it to `docs/results/theory/`: git ignores the `results/` folder.
3. Your GPU type, which features file you used (original or rebuilt), and anything that failed or looked strange.

Commit the files in `docs/results/theory/` on this branch, or send them to Hashir. Do not commit `data/` or model weights.

## 5. Rules

- The seeds (10-14), lambda and the six comparisons were fixed before any run. Do not change them or add seeds after seeing results.
- Report every row, including the ones that go against our guess.
- `random_weights` runs under the name `oracle` in the code, with the oracle signal switched off (`--oracle_mix 0`). It uses no target labels.
- All accuracies here are measured on half of the target domain. Do not put them in a table with other results.
- The signal-strength and target-label-leakage experiments are being run separately. Please do not repeat them here.
