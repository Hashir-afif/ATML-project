# Frozen PACS pair-content results

All five Kaggle shards passed joint verification, with 32 runs per shard and 160 runs in total. The sweep used the original PACS feature cache, a frozen ResNet-18, λ = 1, and 3,000 steps per run. Each shard used two Tesla T4 GPUs with one worker per GPU.

- Training commit: `39298a191ca86a96100a50f9b26db6d060a3f999`
- Feature SHA-256: `873154e352867f8cb3576b6b63d2855a6aae7e4bf233337e1f6bcac81dfb00c2`
- Archives: [0](pair_content_shard_0.zip), [1](pair_content_shard_1.zip), [2](pair_content_shard_2.zip), [3](pair_content_shard_3.zip), [4](pair_content_shard_4.zip)

Initial Kaggle attempts stopped before training because the staged checkout omitted `.gitignore`. The notebook setup was corrected and the jobs retried at the same code commit. Shard 1 ran after a slot opened.

## Target accuracy

Values are percentages at the best source-validation checkpoint, averaged over ten seeds per held-out domain.

| Condition | Art painting | Cartoon | Photo | Sketch | Mean |
|---|---:|---:|---:|---:|---:|
| Oracle, correct pairs | 70.81 | 55.11 | 96.60 | 50.62 | 68.28 |
| Random, correct pairs | 67.99 | 52.82 | 96.38 | 44.52 | 65.43 |
| Oracle, wrong pairs | 66.83 | 53.62 | 96.23 | 43.80 | 65.12 |
| Random, wrong pairs | 67.53 | 53.53 | 96.30 | 43.67 | 65.26 |

## Planned comparisons

Differences are in percentage points. Each seed contributes one difference averaged over the four domains. The 95% t intervals use the ten paired seed-level differences.

| Comparison | Difference | 95% interval |
|---|---:|---:|
| Oracle gain with correct pairs | +2.86 | [+2.04, +3.68] |
| Oracle gain with wrong pairs | −0.14 | [−0.83, +0.54] |
| Correct-pair gain minus wrong-pair gain | +3.00 | [+1.93, +4.06] |

The oracle's advantage was larger with correct pairs in this setup. The wrong-pair interval includes zero. Replacing mined same-class partners with random wrong-class partners changes class agreement and partner selection together, so the interaction measures the effect of that replacement procedure.
