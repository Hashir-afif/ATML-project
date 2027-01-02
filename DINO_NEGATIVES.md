# Do external positive rankings or more negatives help TGP?

Planned on `positive-negative-ablation` from `lambda-one` at `3c2f0d0`. No runs started.

## Design

Repeat the corrected PACS full fine-tuning table for three configurations. The historical
reference is the original batch mining and in-batch denominator in [LAMBDA_ONE.md](LAMBDA_ONE.md).

| Configuration | Positive ranking | Additional negative pool |
| --- | --- | --- |
| dino | Frozen DINOv2-B/14 | None |
| queue | Current model | FIFO of 4,096 features |
| both | Frozen DINOv2-B/14 | FIFO of 4,096 features |

Keep the same cross-domain, same-class A/B candidates and up to 64 lowest cosine
similarities per batch. DINO uses normalized CLS embeddings of fixed image views.
Only source training indices in the current batch are looked up. The ranking change
therefore includes a change of view. ResNet-18 still learns end to end for 5,000 steps.

The FIFO stores detached pre-adapter features from earlier classification batches.
Exclude the current judge domain and same-class negatives. Reapply the current adapter
and projection for the loss and its utility derivative. No gradients go back through old
backbone passes. Entries can repeat or become stale. Report actual eligible counts and
the ratio of weighted pair to classification gradient norms on the adapter at evaluations.

| Comparison per configuration | Seeds | λ | Methods across 4 targets | Runs |
| --- | --- | --- | --- | ---: |
| Discovery | 0–2 | 0.1 | ERM, shuffled, TGP | 36 |
| Confirmation | 3–7 | 0.1 | ERM, shuffled, TGP | 60 |
| Stronger pair loss | 0–7 | 1 | shuffled, TGP | 64 |

Each configuration has 160 executions, including 32 ERM controls shared between its
two strengths. The repeated ERMs across configurations do not add independent seeds.
Use the target accuracy at the first best source-validation checkpoint. The primary
contrast is TGP minus shuffled for **both at λ = 1**. Average paired differences across
four targets within each seed, then use a 95% Student t interval across eight seeds.
Other comparisons are exploratory, including the change in this gap from the historical
reference and the interaction (both − dino − queue + original). Check ERM drift before
interpreting historical comparisons because environments can differ.

## Assignments

A = `mhyderchaudhry`, B = `hyderchaudhry`. Each account has 240 runs.
Each row below represents three separate Kaggle jobs, each requiring **T4 x2**.
The two workers train separate runs concurrently. They never split an individual batch.

| Shard | Runs per config | GPU 0 / GPU 1 | dino owner | Status | queue owner | Status | both owner | Status |
| --- | ---: | --- | --- | --- | --- | --- | --- | --- |
| 0 | 35 | 18 / 17 | Hyder | Completed | Hyder | Complete | Hyder | Completed |
| 1 | 35 | 18 / 17 | Hyder | Completed | Hyder | Complete | Hyder | Completed |
| 2 | 30 | 15 / 15 | Hyder | Completed | Hyder | Complete | Hyder | Running |
| 3 | 30 | 15 / 15 | Hyder | Completed | Hyder | Complete | Hyder | Complete |
| 4 | 30 | 15 / 15 | Hyder | Completed | Hyder | Complete | Hyder | Complete |

## Before launching

These commands only list and check assignments. The account flag checks the declared
owner against the JSON config. It cannot authenticate or switch Kaggle accounts.

```sh
python scripts/positive_negative.py --dry
python scripts/positive_negative.py --commands mhyderchaudhry
python scripts/positive_negative.py --commands hyderchaudhry
```

Use the same clean committed Git checkout and PyTorch/CUDA versions on both accounts.
Install dependencies with `python -m pip install -r requirements.txt`. Keep inputs private.
Use the original `data/pacs_images.pt` or reproduce it with `python scripts/prepare_images.py`.
The required SHA-256 is `23823f42c18a82f1be6399380ed9a5be9e21bdd3bc4c153153942c2c8bc45786`.

Once approved, run `python scripts/prepare_dino.py` once with internet access. Copy the
same `data/pacs_dino.pt` to all dino and both jobs. Queue-only jobs skip this cache.
Ensure pretrained ResNet-18 weights are available. Before scheduling full shards use
`python kaggle/run_positive_negative.py --setup both --time` for a short timing estimate.
Repeat for the other configurations. Check session limits and preserve partial output.

## Running after approval

Run one printed command per notebook from the repository root. For example,

```sh
python -u kaggle/run_positive_negative.py --account mhyderchaudhry --setup both --shard 0
```

The launcher checks devices, runs tests and a short matched-batch check, and writes
per-GPU logs and a shard directory in `/kaggle/working`. To resume, restore the entire
shard directory including its manifest under the same output root and repeat the command.
Verified runs are skipped. An interrupted individual run starts over. Kaggle session
storage must be saved separately before expiry.

Copy the 15 verified `positive_negative_<setup>_shard_<0-4>.zip` files into
`docs/results/fixes/`. Each contains the manifest, results and pair diagnostics.
Then run `python scripts/positive_negative.py` to validate the complete set and write
`docs/results/fixes/positive_negative_summary.txt`. Historical archives remain separate.
