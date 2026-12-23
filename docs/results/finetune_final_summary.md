# Final comparison: `results/finetune_resnet18` (3 seeds x 4 held-out domains, 96 runs)

Target accuracy (%) at the best source-validation checkpoint. Avg = mean over seeds of the 4-domain average (± std over seeds). Worst = mean over seeds of the worst domain.

| Method | Art | Cartoon | Photo | Sketch | **Avg** | Worst | ms/step |
|---|---|---|---|---|---|---|---|
| erm | 83.33 | 78.17 | 95.83 | 76.75 | **83.52** ± 0.63 | 75.62 | 135 |
| **tgp** | 82.98 | 76.08 | 95.81 | 78.14 | **83.25** ± 0.47 | 76.08 | 217 |
| supcon_hard | 83.12 | 77.36 | 95.01 | 77.30 | **83.20** ± 1.31 | 76.86 | 143 |
| supcon | 82.88 | 77.01 | 95.59 | 76.90 | **83.09** ± 0.61 | 76.49 | 140 |
| pcl | 81.23 | 77.93 | 95.93 | 76.91 | **83.00** ± 0.21 | 76.84 | 135 |
| l2rw | 82.05 | 77.49 | 95.35 | 77.08 | **82.99** ± 0.35 | 76.83 | 218 |
| tgp_samedomain | 82.13 | 77.45 | 94.89 | 76.62 | **82.77** ± 0.38 | 76.45 | 221 |
| tgp_shuffled | 82.86 | 77.26 | 95.97 | 74.57 | **82.66** ± 0.84 | 74.57 | 219 |

## Paired: tgp minus each method (same domain and seed, 12 pairs)

| vs | Mean diff | Wins / ties / losses | Wilcoxon p |
|---|---|---|---|
| erm | -0.27 | 4 / 1 / 7 | 0.413 |
| supcon_hard | +0.05 | 6 / 0 / 6 | 1.000 |
| supcon | +0.16 | 7 / 1 / 4 | 0.520 |
| pcl | +0.25 | 6 / 0 / 6 | 0.733 |
| l2rw | +0.26 | 7 / 0 / 5 | 0.569 |
| tgp_samedomain | +0.48 | 7 / 0 / 5 | 0.339 |
| tgp_shuffled | +0.59 | 6 / 0 / 6 | 0.677 |
