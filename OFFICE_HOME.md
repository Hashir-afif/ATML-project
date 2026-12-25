# Office-Home: does the PACS finding hold on a second dataset?

This branch (`office-home`) adds one experiment to the [empirical study](EMPIRICAL_STUDY.md). It is separate so that the code for the
`confirm` shards on `empirical-study` stays fixed while people run them.

**Status:** finished on 25 December, 280 of 280 runs. Results are [below](#results). **Nobody needs to run it again.**

The earlier Office-Home runs used the original code with its bugs. They stay cancelled and are not used here.

## The question

On PACS with a frozen network and a strong pair loss (lambda 1):

- weights computed with the target's own labels ("perfect") beat random weights by about 3 points, so choosing pairs well *can* matter;
- TGP did not get that gain.

If Office-Home shows the same pattern, the finding holds on two datasets. If not, the answer depends on the dataset. We report either.

## The setup

Office-Home has 65 classes of everyday objects in four styles (art, clipart, product, real world). We train on three and test on the fourth.

| Choice | Why |
|---|---|
| Frozen ResNet-18 features, extracted once | Same as the PACS analysis, and cheap |
| Each step: 8 classes, 4 images of each per source style | Random batches hold only a handful of same-class pairs from 65 classes, so "use the 64 hardest" did nothing. Now there are 128 to choose from |
| Every method uses these batches, ERM included | Otherwise we would be comparing batches, not methods. For one seed, all methods see identical batches |
| The judge: 128 images of the same 8 classes, from images never used for training | Repeats an image only if a class has too few |
| "Perfect" weights use the same kind of judge batch, but from the target style | The only difference from TGP is which style judges |
| Half of the target is used only by "perfect", "noise" and `erm_target`. All methods are tested on the other half | No method is tested on images it has used |
| Corrected flags as on PACS: `--fix_sampling --probe_holdout 0.2 --denominator neg`; TGP with floor 0, clip 3 | |

## The runs (fixed before starting: 280)

5 seeds x 4 targets x 14 variants:

- `erm`, and `erm_random` (ERM with ordinary random batches, to check the sampler)
- `supcon`, `tgp`, `tgp_shuffled`, `perfect`, `noise`, `erm_target`, each at lambda 0.3 and 1.0

`erm_target` trains directly on the labelled target images that "perfect" uses. If it does as well, the gain of "perfect" may be mostly
label leakage. `perfect`, `noise` and `erm_target` use target labels: they are analysis tools, not methods.

**Main comparisons:** `perfect - noise` and `tgp - tgp_shuffled`, at both lambdas, paired by seed. We report every method and both
lambdas, and nobody adds seeds or changes settings after seeing results.

**Safety check.** The 40 ERM runs go first. If class-balanced batches cost ERM more than 2 points, everything stops. The decision uses
source validation accuracy, so no target label influences it; the target difference is only printed.

### The check was triggered, and we continued

The first attempt stopped after the 40 ERM runs (5 seeds):

| ERM with | Source validation | Target |
|---|---|---|
| ordinary batches | 77.17 | 59.89 |
| class-balanced batches | 74.51 | 59.28 |
| difference | **-2.66** | -0.62 [-1.12, -0.11] |

A likely reason: each step shows only 8 of the 65 classes. We continued with the same settings, because the main comparisons are between methods that
all use the same batches. This was decided on 25 December, after seeing these ERM numbers but **before any result with a pair loss**. Two rules follow:

1. The report must say that the check was triggered and that we continued, with both differences.
2. A method beats plain training only if it beats `erm_random`, the stronger ERM.

## Results

Target accuracy in %, 5 seeds. Differences are paired by seed, with 95% intervals. Full table: [officehome_frozen_summary.txt](docs/results/officehome_frozen_summary.txt).

| Comparison | lambda 0.3 | lambda 1.0 |
|---|---|---|
| **perfect - random weights (`noise`)** | -0.23 [-0.70, +0.24] | -0.19 [-0.90, +0.52] |
| **TGP - TGP-shuffled** | -0.24 [-0.79, +0.30] | +0.47 [-0.08, +1.03] |
| TGP - ordinary ERM (`erm_random`) | -0.71 [-1.38, -0.03] | -1.08 [-1.74, -0.42] |
| perfect - `erm_target` | -11.67 [-12.09, -11.25] | -15.62 [-16.12, -15.13] |

1. **The PACS pattern does not repeat.** On PACS, perfect weights beat random ones by 3.2 points at lambda 1. Here they gain nothing.
2. **TGP does not beat plain training.** It is below ordinary ERM at both lambdas.
3. **The labels are worth a lot, but weighting does not pass that on.** Training directly on the labelled target images reaches 74.3 at lambda 1;
   perfect weights, which use the same images as a judge, reach 58.7.

**Limits**
- The safety check was triggered (see above): balanced batches cost ERM 0.62 points on the target.
- "Perfect" is not identical on the two datasets. On PACS its judge is the whole labelled target half at every step; here it is 128 images of the
  batch's 8 classes, to match TGP's judge. Part of the difference may come from that.
- One frozen backbone, and two lambdas.

## Follow-up: a judge with the whole target half

**Planned on 25 December, after seeing the results above, and before any of these runs.** It is not part of the original plan, and the report must say so.

**Question:** did perfect weights fail here only because their judge was smaller than on PACS? `perfect_full` uses the whole labelled target half at
every step, exactly as on PACS. Everything else stays the same.

**120 runs:** `perfect_full`, `erm_target_full` (plain training plus the same target images, used openly) and `noise` again, at lambda 0.3 and 1.0, 5 seeds,
4 targets. `noise` does not use a judge, so it must match the earlier runs exactly; that checks that the two sessions are comparable.

**Main comparison:** `perfect_full - noise`.
- Clearly above 0: the smaller judge was the reason, and the PACS pattern does repeat with a strong enough judge.
- Interval includes 0, or below 0: the smaller judge does not explain it. The difference between the datasets stands.

### Result of the follow-up (25 December, 120 of 120 runs)

Full table: [officehome_followup_summary.txt](docs/results/officehome_followup_summary.txt). The 40 repeated `noise` runs match the main experiment exactly.

| Comparison | lambda 0.3 | lambda 1.0 |
|---|---|---|
| **`perfect_full` - random weights (main comparison)** | +0.15 [-0.48, +0.79] | +0.34 [-0.31, +0.98] |
| `perfect_full` - `perfect` (whole half against 128 images) | +0.38 [-0.41, +1.17] | +0.53 [+0.10, +0.96] |
| `perfect_full` - ordinary ERM (`erm_random`) | -0.20 [-0.80, +0.41] | -0.68 [-1.41, +0.05] |
| `perfect_full` - `erm_target_full` | -12.87 [-13.39, -12.35] | -15.06 [-15.39, -14.72] |

**By the rule fixed above, the smaller judge does not explain the missing gain.** The larger judge is at most slightly better, and even it does not
clearly beat random weights. The intervals allow a gain of about 1 point at most, against 3.2 points on PACS. The same target images used openly for training add
about 13 to 15 points more than using them as a judge.

## Running it again (only if the first run is lost)

Kaggle notebook with GPU T4 x2, Internet on and the `GITHUB_TOKEN` secret (see [EMPIRICAL_STUDY.md](EMPIRICAL_STUDY.md), step 2), then Save & Run All:

```python
import os, subprocess
from kaggle_secrets import UserSecretsClient
token = UserSecretsClient().get_secret("GITHUB_TOKEN")
if not os.path.isdir("/tmp/repo"):
    subprocess.run(["git", "clone", "-q", "-b", "office-home", f"https://{token}@github.com/Hashir-afif/ATML-project.git", "/tmp/repo"], check=True)
!python -u /tmp/repo/kaggle/run_officehome.py --after_check
```

It builds the features, runs the tests (**16 passed**), trains, prints the tables and writes `officehome_frozen.zip`.

## Reading the results

Unpack `docs/results/officehome_frozen.zip` in the main folder of the repo, then:

```bash
python scripts/run_officehome.py summary
```

## Files

| Path | What |
|---|---|
| `scripts/run_officehome.py` | The run list, the safety check and the tables |
| `scripts/prepare_officehome_feats.py` | Feature extraction |
| `kaggle/run_officehome.py` | Does everything in order on Kaggle |
| `tgp/data.py` (`ClassTable`), `tgp/train.py` (`--classes_per_batch`) | Class-balanced batches and judges |
| `tests/test_officehome.py` | Checks the batches, the judges and the run list |
