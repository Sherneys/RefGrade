### T2 FiveK expert - 500 test cases from 500 photos

| ID | Method | dE00 (lower) | PSNR (higher) | SSIM (higher) | LPIPS (lower) | theta-MAE (lower) | Time / img (s) |
|---|---|---|---|---|---|---|---|
| - | No edit (source as is) | 13.117 | 17.698 | 0.722 | 0.165 | n/a | 0.0003 |
| B0 | Reinhard colour transfer (classical baseline) | 18.277 | 15.583 | 0.662 | 0.270 | n/a | 0.0009 |
| M1 | Classical optimisation of theta | 18.013 | 15.388 | 0.645 | 0.283 | n/a | 2.1385 |
| M2 | Deep-learning regressor, full loss | 13.695 | 17.367 | 0.697 | 0.167 | n/a | 0.0034 |
| A1 | Adjustment 1 - M2 trained with theta-loss only | 13.118 | 17.698 | 0.722 | 0.165 | n/a | 0.0033 |
| A2 | Adjustment 2 - M2 prediction refined by M1 (hybrid) | 17.772 | 15.551 | 0.657 | 0.270 | n/a | 0.7226 |

Device: cuda. Time is wall-clock per image inside a batch of 1.
