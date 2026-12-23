# Final comparison: `results\final` (3 seeds x 4 held-out domains, 96 runs)

Target accuracy (%) at the best source-validation checkpoint. Avg = mean over seeds of the 4-domain average (± std over seeds). Worst = mean over seeds of the worst domain.

| Method | Art | Cartoon | Photo | Sketch | **Avg** | Worst | ms/step |
|---|---|---|---|---|---|---|---|
| l2rw | 69.69 | 53.56 | 95.91 | 47.22 | **66.59** ± 0.37 | 47.22 | 9 |
| supcon_hard | 70.05 | 53.30 | 95.53 | 47.31 | **66.55** ± 0.11 | 47.31 | 4 |
| tgp_shuffled | 70.12 | 53.28 | 95.41 | 45.57 | **66.09** ± 0.83 | 45.57 | 7 |
| **tgp** | 70.62 | 52.92 | 95.89 | 43.97 | **65.85** ± 0.28 | 43.97 | 8 |
| supcon | 70.12 | 53.21 | 95.35 | 44.46 | **65.78** ± 0.48 | 44.46 | 3 |
| tgp_samedomain | 69.91 | 52.60 | 95.47 | 44.33 | **65.58** ± 0.45 | 44.33 | 8 |
| pcl | 69.22 | 53.77 | 95.39 | 43.69 | **65.52** ± 0.57 | 43.69 | 3 |
| erm | 68.86 | 53.57 | 95.73 | 43.45 | **65.40** ± 0.19 | 43.45 | 1 |

## Paired: tgp minus each method (same domain and seed, 12 pairs)

| vs | Mean diff | Wins / ties / losses | Wilcoxon p |
|---|---|---|---|
| l2rw | -0.75 | 4 / 0 / 8 | 0.176 |
| supcon_hard | -0.70 | 6 / 0 / 6 | 0.519 |
| tgp_shuffled | -0.25 | 5 / 1 / 6 | 0.898 |
| supcon | +0.07 | 7 / 0 / 5 | 0.677 |
| tgp_samedomain | +0.27 | 6 / 1 / 5 | 0.426 |
| pcl | +0.33 | 7 / 0 / 5 | 0.339 |
| erm | +0.45 | 7 / 0 / 5 | 0.556 |
