| Variant | Pre-train | Steps | Probe top-1 @ep50 | Probe top-5 @ep50 | Final top-1 (last probe ep) | Best top-1 |
|---|---|---|---|---|---|---|
| PCD (20ep) | 20 ep, 164 it/ep, bs 256 | 3,280 | 65.72 | 88.00 | 65.72 (ep 50) | 65.72 |
| PCD-region (20ep) | 20 ep, 164 it/ep, bs 256 | 3,280 | 65.46 | 88.50 | 65.46 (ep 50) | 65.58 |
| PCD-region k=1 (20ep) | 20 ep, 164 it/ep, bs 256 | 3,280 | 62.44 | 86.60 | 62.44 (ep 50) | 62.44 |
| PCD-xattn (30ep) | 30 ep, 494 it/ep, bs 256 | 14,820 | 76.12 | 93.10 | 76.12 (ep 50) | 76.12 |
| PCD-DN full (50ep) | 50 ep, 989 it/ep, bs 128 | 49,450 | 75.82 | 92.50 | 75.76 (ep 100) | 76.00 |
