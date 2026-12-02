### T1 synthetic - 2000 test cases from 500 photos

| ID | Method | dE00 (lower) | PSNR (higher) | SSIM (higher) | LPIPS (lower) | theta-MAE (lower) | Time / img (s) |
|---|---|---|---|---|---|---|---|
| - | No edit (source as is) | 8.439 | 23.275 | 0.895 | 0.106 | n/a | 0.0000 |
| M2 | Deep-learning regressor, full loss | 6.319 | 25.512 | 0.925 | 0.064 | 0.269 | 0.0002 |
| A1 | Adjustment 1 - M2 trained with theta-loss only | 6.199 | 25.548 | 0.929 | 0.062 | 0.267 | 0.0002 |
| A2 | Adjustment 2 - M2 prediction refined by M1 (hybrid) | 14.005 | 17.770 | 0.773 | 0.199 | 0.358 | 0.0469 |

Device: cuda. Time is wall-clock per image inside a batch of 16.
