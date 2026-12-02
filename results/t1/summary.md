### T1 synthetic - 2000 test cases from 500 photos

| ID | Method | dE00 (lower) | PSNR (higher) | SSIM (higher) | LPIPS (lower) | theta-MAE (lower) | Time / img (s) |
|---|---|---|---|---|---|---|---|
| - | No edit (source as is) | 8.439 | 23.275 | 0.895 | 0.106 | n/a | 0.0000 |
| B0 | Reinhard colour transfer (classical baseline) | 15.066 | 17.483 | 0.761 | 0.212 | n/a | 0.0001 |
| M1 | Classical optimisation of theta | 14.277 | 17.495 | 0.760 | 0.213 | 0.373 | 0.1402 |
| M2 | Deep-learning regressor, full loss | 6.430 | 25.386 | 0.925 | 0.066 | 0.250 | 0.0002 |
| A1 | Adjustment 1 - M2 trained with theta-loss only | 8.439 | 23.275 | 0.895 | 0.106 | 0.250 | 0.0002 |
| A2 | Adjustment 2 - M2 prediction refined by M1 (hybrid) | 13.997 | 17.767 | 0.773 | 0.199 | 0.358 | 0.0474 |

Device: cuda. Time is wall-clock per image inside a batch of 16.
