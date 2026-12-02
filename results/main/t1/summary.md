### T1 synthetic - 2000 test cases, first run and L2 models together

| ID | Method | dE00 (lower) | PSNR (higher) | SSIM (higher) | LPIPS (lower) | theta-MAE (lower) | dE00 against no edit (95% interval) | Cases better than no edit | Time / img (s) |
|---|---|---|---|---|---|---|---|---|---|
| - | No edit (source as is) | 8.439 | 23.275 | 0.895 | 0.106 | n/a |  |  | 0.0000 |
| B0 | Reinhard colour transfer (classical baseline) | 15.066 | 17.483 | 0.761 | 0.212 | n/a | +6.63 [+6.24, +7.00] | 22% | 0.0001 |
| M1 | Classical optimisation of theta | 14.277 | 17.495 | 0.760 | 0.213 | 0.373 | +5.84 [+5.49, +6.17] | 23% | 0.1402 |
| M2 | Deep-learning regressor, full loss | 6.430 | 25.386 | 0.925 | 0.066 | 0.250 | -2.01 [-2.23, -1.79] | 69% | 0.0002 |
| A1 | Adjustment 1 - M2 trained with theta-loss only | 8.439 | 23.275 | 0.895 | 0.106 | 0.250 | 0.00 |  | 0.0002 |
| A2 | Adjustment 2 - M2 prediction refined by M1 (hybrid) | 13.997 | 17.767 | 0.773 | 0.199 | 0.358 | +5.56 [+5.20, +5.89] | 24% | 0.0474 |
| A3 | Adjustment 3 - M2 trained with an L2 theta-loss | 6.319 | 25.512 | 0.925 | 0.064 | 0.269 | -2.12 [-2.33, -1.92] | 69% | 0.0002 |
| A1+A3 | Adjustments 1 and 3 - theta-loss only, L2 | 6.199 | 25.548 | 0.929 | 0.062 | 0.267 | -2.24 [-2.43, -2.05] | 71% | 0.0002 |

Adjustments against M2, same cases:

| ID | dE00 against M2 (95% interval) | Cases better than M2 |
|---|---|---|
| A1 | +2.01 [+1.79, +2.23] | 31% |
| A2 | +7.57 [+7.30, +7.83] | 7% |
| A3 | -0.11 [-0.19, -0.03] | 52% |
| A1+A3 | -0.23 [-0.33, -0.13] | 54% |

Joined from results/t1/ and results/l2/t1/ by scripts/combine_results.py. In the 'against' columns negative is better.
