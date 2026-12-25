# How to run the three jobs on Kaggle

Thank you for doing this! Everything is prepared: you upload one file, press Run three times and send back three zip files. There is nothing to type or change.
**Never send anyone your Kaggle password or API key.** Nobody needs them.

## Before you start
- At least **20 GPU hours** left (kaggle.com → your picture → *Settings* → *Quotas*; they reset on Saturday 26 December at 05:00). The jobs should need about 5 to 8.
- Your phone number is verified on Kaggle, otherwise there is no GPU.
- You have `atml-dec26-data.zip`, `job_A.ipynb`, `job_B.ipynb` and `job_C.ipynb`.

## 1. The dataset (once)
If Hashir shared the dataset with your account, skip this step. Otherwise: *Create → New Dataset*, drop in `atml-dec26-data.zip`, use the name `atml-dec26-data`,
keep it **Private**, press *Create* and wait until it is ready.

## 2. Run the jobs, in the order A, B, C
1. *Create → New Notebook*, then *File → Import Notebook* and choose `job_A.ipynb`.
2. *Add Input* (right side) → *Your Work* or *Shared with you* → `atml-dec26-data` → **+**.
3. *Settings → Accelerator →* **GPU T4 x2**. Please use T4 x2 for all jobs, never P100. Internet can stay off.
4. *Save Version* → **Save & Run All (Commit)** → *Save*. You can now close the browser.
5. Do the same with `job_B.ipynb` and then `job_C.ipynb`. A and B may run at the same time if Kaggle allows it.

## 3. What success looks like
Open the notebook's log. After a few minutes it prints an expected total time. At the end it says `COMPLETE: 240 of 240` (B: 200, C: 30). Please do not
judge or repeat a job because of its numbers.

## 4. If it stops
| The log says | Do this |
|---|---|
| `STOP: no GPU` or `this GPU does not work` | Set the accelerator to GPU T4 x2 and press *Save & Run All* again |
| `STOP: the dataset ... is not attached` | Do step 2.2 again |
| `NOT COMPLETE`, or Kaggle cut it off | Open the same notebook, *Add Input → Your Work → Notebook output* and choose this notebook's own output, then *Save & Run All* again. It continues where it stopped |
| Anything else | Send Hashir the last 30 lines of the log. Please do not change the code |

## 5. Send back
From each finished notebook, *Output* tab: **`results_A.zip`**, **`results_B.zip`**, **`results_C.zip`**. Send them to Hashir, even if a job is not complete.
