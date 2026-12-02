### T2 FiveK expert - 500 test cases, first run and L2 models together

| ID | Method | dE00 (lower) | PSNR (higher) | SSIM (higher) | LPIPS (lower) | theta-MAE (lower) | dE00 against no edit (95% interval) | Cases better than no edit | Time / img (s) |
|---|---|---|---|---|---|---|---|---|---|
| - | No edit (source as is) | 13.117 | 17.698 | 0.722 | 0.165 | n/a |  |  | 0.0003 |
| B0 | Reinhard colour transfer (classical baseline) | 18.277 | 15.583 | 0.662 | 0.270 | n/a | +5.16 [+4.42, +5.91] | 25% | 0.0009 |
| M1 | Classical optimisation of theta | 18.013 | 15.388 | 0.645 | 0.283 | n/a | +4.90 [+4.19, +5.60] | 24% | 2.1385 |
| M2 | Deep-learning regressor, full loss | 13.695 | 17.367 | 0.697 | 0.167 | n/a | +0.58 [+0.24, +0.91] | 41% | 0.0034 |
| A1 | Adjustment 1 - M2 trained with theta-loss only | 13.118 | 17.698 | 0.722 | 0.165 | n/a | 0.00 |  | 0.0033 |
| A2 | Adjustment 2 - M2 prediction refined by M1 (hybrid) | 17.772 | 15.551 | 0.657 | 0.270 | n/a | +4.65 [+3.95, +5.35] | 26% | 0.7226 |
| A3 | Adjustment 3 - M2 trained with an L2 theta-loss | 14.266 | 16.938 | 0.690 | 0.172 | n/a | +1.15 [+0.88, +1.41] | 34% | 0.0034 |
| A1+A3 | Adjustments 1 and 3 - theta-loss only, L2 | 14.001 | 17.109 | 0.686 | 0.168 | n/a | +0.88 [+0.62, +1.15] | 36% | 0.0033 |

Adjustments against M2, same cases:

| ID | dE00 against M2 (95% interval) | Cases better than M2 |
|---|---|---|
| A1 | -0.58 [-0.91, -0.24] | 59% |
| A2 | +4.08 [+3.35, +4.81] | 28% |
| A3 | +0.57 [+0.39, +0.75] | 36% |
| A1+A3 | +0.31 [+0.10, +0.53] | 46% |

Joined from results/t2/ and results/l2/t2/ by scripts/combine_results.py. In the 'against' columns negative is better.
