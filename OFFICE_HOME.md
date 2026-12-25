# Office-Home: does the PACS finding hold on a second dataset?

This branch (`office-home`) adds one experiment to the [empirical study](EMPIRICAL_STUDY.md). It is separate so that the code for the
`confirm` shards on `empirical-study` stays fixed while people run them.

**Status:** running since 25 December, evening, on one account that Hashir arranged. **Please don't start your own copy.** All 280 runs
must share one feature file, and rebuilding that file gives slightly different numbers.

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

It builds the features, runs the tests (**15 passed**), trains, prints the tables and writes `officehome_frozen.zip`.

## Reading the results

Unpack `officehome_frozen.zip` in the main folder of the repo, then:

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
