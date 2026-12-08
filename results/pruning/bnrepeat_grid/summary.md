# Repeated BN refreshes, random-image Taylor controls and a second training checkpoint

LFW verification accuracy (%), equal-weight mean over the four held-out probe regions (eyes, mouth + nose, upper half, lower half). One-shot layerwise pruning of 19 non-stem convolutions; values are means over scoring seeds 42–44. A BN refresh re-estimates every BatchNorm mean and variance on 2,048 augmented CASIA training photos (forward passes only, weights fixed).

## Training checkpoint 42

BN refresh repeated on 5 independent photo draw(s). *Draw SD* is the sample SD across draws within a scoring seed, averaged over scoring seeds; *max range* is the largest max − min across draws in any scoring seed.

| Method | Sparsity | One-shot | BN (original draw) | BN (mean of draws) | Draw SD (pp) | Max range (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Dense-Aug (unpruned) | — | 95.66 | 95.60 | 95.66 | 0.06 | 0.12 |
| Random | 50% | 56.93 | 78.21 | 78.16 | 0.08 | 0.32 |
| Random | 60% | 54.87 | 67.33 | 67.47 | 0.14 | 0.44 |
| Random | 70% | 54.08 | 57.61 | 57.68 | 0.17 | 0.55 |
| Random | 80% | 54.11 | 52.37 | 52.55 | 0.14 | 0.63 |
| Random | 90% | 53.05 | 51.34 | 51.20 | 0.15 | 0.41 |
| Magnitude | 50% | 94.93 | 95.10 | 95.05 | 0.05 | 0.12 |
| Magnitude | 60% | 93.21 | 94.51 | 94.47 | 0.04 | 0.08 |
| Magnitude | 70% | 86.68 | 92.84 | 92.89 | 0.04 | 0.11 |
| Magnitude | 80% | 67.83 | 88.57 | 88.59 | 0.10 | 0.26 |
| Magnitude | 90% | 58.58 | 74.91 | 75.15 | 0.18 | 0.47 |
| Clean-Taylor | 50% | 88.19 | 90.49 | 90.54 | 0.07 | 0.20 |
| Clean-Taylor | 60% | 66.63 | 86.88 | 87.00 | 0.11 | 0.30 |
| Clean-Taylor | 70% | 54.19 | 78.15 | 78.26 | 0.12 | 0.35 |
| Clean-Taylor | 80% | 52.75 | 58.04 | 58.19 | 0.23 | 0.59 |
| Clean-Taylor | 90% | 54.69 | 49.98 | 50.09 | 0.11 | 0.31 |
| Occ-Taylor | 50% | 93.73 | 92.58 | 92.56 | 0.06 | 0.17 |
| Occ-Taylor | 60% | 79.25 | 89.76 | 89.80 | 0.07 | 0.21 |
| Occ-Taylor | 70% | 59.47 | 83.10 | 83.27 | 0.14 | 0.45 |
| Occ-Taylor | 80% | 58.91 | 64.23 | 64.30 | 0.33 | 0.95 |
| Occ-Taylor | 90% | 54.80 | 50.71 | 50.78 | 0.21 | 0.60 |
| Mixed-Taylor | 50% | 93.71 | 92.31 | 92.36 | 0.09 | 0.28 |
| Mixed-Taylor | 60% | 74.49 | 89.62 | 89.62 | 0.09 | 0.30 |
| Mixed-Taylor | 70% | 55.40 | 82.45 | 82.45 | 0.09 | 0.31 |
| Mixed-Taylor | 80% | 57.42 | 63.57 | 63.55 | 0.25 | 0.75 |
| Mixed-Taylor | 90% | 54.80 | 51.67 | 51.66 | 0.15 | 0.46 |
| OAGP (α = 0.5) | 50% | 92.82 | 92.23 | 92.24 | 0.03 | 0.11 |
| OAGP (α = 0.5) | 60% | 73.25 | 89.43 | 89.38 | 0.10 | 0.35 |
| OAGP (α = 0.5) | 70% | 55.63 | 82.08 | 82.12 | 0.09 | 0.27 |
| OAGP (α = 0.5) | 80% | 54.63 | 62.72 | 62.85 | 0.26 | 0.77 |
| OAGP (α = 0.5) | 90% | 53.73 | 51.35 | 51.34 | 0.17 | 0.48 |
| Condition-Max | 50% | 93.76 | 92.44 | 92.44 | 0.09 | 0.25 |
| Condition-Max | 60% | 78.79 | 89.96 | 89.99 | 0.07 | 0.20 |
| Condition-Max | 70% | 56.44 | 83.07 | 83.11 | 0.13 | 0.42 |
| Condition-Max | 80% | 57.36 | 64.34 | 64.34 | 0.20 | 0.74 |
| Condition-Max | 90% | 53.80 | 50.90 | 50.83 | 0.11 | 0.33 |
| Shuffled-Taylor | 50% | 59.18 | 85.64 | 85.61 | 0.11 | 0.30 |
| Shuffled-Taylor | 60% | 61.83 | 81.48 | 81.48 | 0.10 | 0.26 |
| Shuffled-Taylor | 70% | 60.86 | 75.06 | 75.02 | 0.11 | 0.36 |
| Shuffled-Taylor | 80% | 57.43 | 67.65 | 67.81 | 0.16 | 0.69 |
| Shuffled-Taylor | 90% | 54.12 | 57.41 | 57.45 | 0.17 | 0.41 |
| Noise-Taylor | 50% | 61.50 | 84.53 | 84.47 | 0.10 | 0.42 |
| Noise-Taylor | 60% | 56.96 | 80.90 | 80.73 | 0.15 | 0.41 |
| Noise-Taylor | 70% | 57.57 | 75.19 | 75.02 | 0.16 | 0.59 |
| Noise-Taylor | 80% | 55.92 | 67.05 | 66.94 | 0.11 | 0.40 |
| Noise-Taylor | 90% | 55.64 | 58.52 | 58.54 | 0.09 | 0.28 |

Orderings after the BN refresh, counted over scoring seeds × BN draws:

| Sparsity | Magnitude highest | Occ-Taylor > Clean-Taylor | Condition-Max > OAGP | Shuffled-Taylor < Clean-Taylor | Noise-Taylor < Clean-Taylor |
|---:|---:|---:|---:|---:|---:|
| 50% | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 |
| 60% | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 |
| 70% | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 |
| 80% | 15/15 | 15/15 | 15/15 | 0/15 | 0/15 |
| 90% | 15/15 | 14/15 | 5/15 | 0/15 | 0/15 |

## Training checkpoint 43

BN refresh repeated on 1 independent photo draw(s). *Draw SD* is the sample SD across draws within a scoring seed, averaged over scoring seeds; *max range* is the largest max − min across draws in any scoring seed.

| Method | Sparsity | One-shot | BN (original draw) | BN (mean of draws) | Draw SD (pp) | Max range (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Dense-Aug (unpruned) | — | 95.83 | 95.89 | 95.89 |  | 0.00 |
| Random | 50% | 57.06 | 78.18 | 78.18 |  | 0.00 |
| Random | 60% | 55.36 | 68.40 | 68.40 |  | 0.00 |
| Random | 70% | 54.71 | 58.00 | 58.00 |  | 0.00 |
| Random | 80% | 53.35 | 53.03 | 53.03 |  | 0.00 |
| Random | 90% | 52.28 | 51.07 | 51.07 |  | 0.00 |
| Magnitude | 50% | 94.99 | 95.20 | 95.20 |  | 0.00 |
| Magnitude | 60% | 93.29 | 94.45 | 94.45 |  | 0.00 |
| Magnitude | 70% | 83.88 | 92.76 | 92.76 |  | 0.00 |
| Magnitude | 80% | 70.22 | 88.99 | 88.99 |  | 0.00 |
| Magnitude | 90% | 57.56 | 76.58 | 76.58 |  | 0.00 |
| Clean-Taylor | 50% | 90.20 | 91.21 | 91.21 |  | 0.00 |
| Clean-Taylor | 60% | 64.90 | 88.30 | 88.30 |  | 0.00 |
| Clean-Taylor | 70% | 56.21 | 79.47 | 79.47 |  | 0.00 |
| Clean-Taylor | 80% | 57.17 | 58.36 | 58.36 |  | 0.00 |
| Clean-Taylor | 90% | 52.53 | 50.76 | 50.76 |  | 0.00 |
| Occ-Taylor | 50% | 93.77 | 92.51 | 92.51 |  | 0.00 |
| Occ-Taylor | 60% | 80.63 | 89.71 | 89.71 |  | 0.00 |
| Occ-Taylor | 70% | 64.39 | 82.31 | 82.31 |  | 0.00 |
| Occ-Taylor | 80% | 58.56 | 60.68 | 60.68 |  | 0.00 |
| Occ-Taylor | 90% | 52.73 | 50.85 | 50.85 |  | 0.00 |
| Mixed-Taylor | 50% | 92.83 | 92.49 | 92.49 |  | 0.00 |
| Mixed-Taylor | 60% | 77.58 | 89.64 | 89.64 |  | 0.00 |
| Mixed-Taylor | 70% | 62.62 | 82.69 | 82.69 |  | 0.00 |
| Mixed-Taylor | 80% | 61.17 | 61.24 | 61.24 |  | 0.00 |
| Mixed-Taylor | 90% | 52.38 | 50.59 | 50.59 |  | 0.00 |
| OAGP (α = 0.5) | 50% | 92.20 | 92.34 | 92.34 |  | 0.00 |
| OAGP (α = 0.5) | 60% | 76.21 | 89.63 | 89.63 |  | 0.00 |
| OAGP (α = 0.5) | 70% | 62.52 | 82.06 | 82.06 |  | 0.00 |
| OAGP (α = 0.5) | 80% | 59.90 | 61.06 | 61.06 |  | 0.00 |
| OAGP (α = 0.5) | 90% | 52.63 | 50.38 | 50.38 |  | 0.00 |
| Condition-Max | 50% | 93.58 | 92.46 | 92.46 |  | 0.00 |
| Condition-Max | 60% | 78.99 | 90.06 | 90.06 |  | 0.00 |
| Condition-Max | 70% | 63.50 | 83.13 | 83.13 |  | 0.00 |
| Condition-Max | 80% | 60.03 | 61.52 | 61.52 |  | 0.00 |
| Condition-Max | 90% | 52.85 | 51.01 | 51.01 |  | 0.00 |
| Shuffled-Taylor | 50% | 65.62 | 85.87 | 85.87 |  | 0.00 |
| Shuffled-Taylor | 60% | 62.27 | 81.73 | 81.73 |  | 0.00 |
| Shuffled-Taylor | 70% | 60.94 | 77.21 | 77.21 |  | 0.00 |
| Shuffled-Taylor | 80% | 62.95 | 67.87 | 67.87 |  | 0.00 |
| Shuffled-Taylor | 90% | 56.47 | 55.54 | 55.54 |  | 0.00 |
| Noise-Taylor | 50% | 70.26 | 85.03 | 85.03 |  | 0.00 |
| Noise-Taylor | 60% | 62.73 | 79.98 | 79.98 |  | 0.00 |
| Noise-Taylor | 70% | 57.28 | 73.56 | 73.56 |  | 0.00 |
| Noise-Taylor | 80% | 55.48 | 67.31 | 67.31 |  | 0.00 |
| Noise-Taylor | 90% | 55.48 | 58.53 | 58.53 |  | 0.00 |

Orderings after the BN refresh, counted over scoring seeds × BN draws:

| Sparsity | Magnitude highest | Occ-Taylor > Clean-Taylor | Condition-Max > OAGP | Shuffled-Taylor < Clean-Taylor | Noise-Taylor < Clean-Taylor |
|---:|---:|---:|---:|---:|---:|
| 50% | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| 60% | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| 70% | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| 80% | 3/3 | 3/3 | 2/3 | 0/3 | 0/3 |
| 90% | 3/3 | 2/3 | 3/3 | 0/3 | 0/3 |

## Both training checkpoints (original BN draw)

| Method | Sparsity | One-shot 42 | BN 42 | One-shot 43 | BN 43 |
|---|---:|---:|---:|---:|---:|
| Dense-Aug (unpruned) | — | 95.66 | 95.60 | 95.83 | 95.89 |
| Random | 50% | 56.93 | 78.21 | 57.06 | 78.18 |
| Random | 60% | 54.87 | 67.33 | 55.36 | 68.40 |
| Random | 70% | 54.08 | 57.61 | 54.71 | 58.00 |
| Random | 80% | 54.11 | 52.37 | 53.35 | 53.03 |
| Random | 90% | 53.05 | 51.34 | 52.28 | 51.07 |
| Magnitude | 50% | 94.93 | 95.10 | 94.99 | 95.20 |
| Magnitude | 60% | 93.21 | 94.51 | 93.29 | 94.45 |
| Magnitude | 70% | 86.68 | 92.84 | 83.88 | 92.76 |
| Magnitude | 80% | 67.83 | 88.57 | 70.22 | 88.99 |
| Magnitude | 90% | 58.58 | 74.91 | 57.56 | 76.58 |
| Clean-Taylor | 50% | 88.19 | 90.49 | 90.20 | 91.21 |
| Clean-Taylor | 60% | 66.63 | 86.88 | 64.90 | 88.30 |
| Clean-Taylor | 70% | 54.19 | 78.15 | 56.21 | 79.47 |
| Clean-Taylor | 80% | 52.75 | 58.04 | 57.17 | 58.36 |
| Clean-Taylor | 90% | 54.69 | 49.98 | 52.53 | 50.76 |
| Occ-Taylor | 50% | 93.73 | 92.58 | 93.77 | 92.51 |
| Occ-Taylor | 60% | 79.25 | 89.76 | 80.63 | 89.71 |
| Occ-Taylor | 70% | 59.47 | 83.10 | 64.39 | 82.31 |
| Occ-Taylor | 80% | 58.91 | 64.23 | 58.56 | 60.68 |
| Occ-Taylor | 90% | 54.80 | 50.71 | 52.73 | 50.85 |
| Mixed-Taylor | 50% | 93.71 | 92.31 | 92.83 | 92.49 |
| Mixed-Taylor | 60% | 74.49 | 89.62 | 77.58 | 89.64 |
| Mixed-Taylor | 70% | 55.40 | 82.45 | 62.62 | 82.69 |
| Mixed-Taylor | 80% | 57.42 | 63.57 | 61.17 | 61.24 |
| Mixed-Taylor | 90% | 54.80 | 51.67 | 52.38 | 50.59 |
| OAGP (α = 0.5) | 50% | 92.82 | 92.23 | 92.20 | 92.34 |
| OAGP (α = 0.5) | 60% | 73.25 | 89.43 | 76.21 | 89.63 |
| OAGP (α = 0.5) | 70% | 55.63 | 82.08 | 62.52 | 82.06 |
| OAGP (α = 0.5) | 80% | 54.63 | 62.72 | 59.90 | 61.06 |
| OAGP (α = 0.5) | 90% | 53.73 | 51.35 | 52.63 | 50.38 |
| Condition-Max | 50% | 93.76 | 92.44 | 93.58 | 92.46 |
| Condition-Max | 60% | 78.79 | 89.96 | 78.99 | 90.06 |
| Condition-Max | 70% | 56.44 | 83.07 | 63.50 | 83.13 |
| Condition-Max | 80% | 57.36 | 64.34 | 60.03 | 61.52 |
| Condition-Max | 90% | 53.80 | 50.90 | 52.85 | 51.01 |
| Shuffled-Taylor | 50% | 59.18 | 85.64 | 65.62 | 85.87 |
| Shuffled-Taylor | 60% | 61.83 | 81.48 | 62.27 | 81.73 |
| Shuffled-Taylor | 70% | 60.86 | 75.06 | 60.94 | 77.21 |
| Shuffled-Taylor | 80% | 57.43 | 67.65 | 62.95 | 67.87 |
| Shuffled-Taylor | 90% | 54.12 | 57.41 | 56.47 | 55.54 |
| Noise-Taylor | 50% | 61.50 | 84.53 | 70.26 | 85.03 |
| Noise-Taylor | 60% | 56.96 | 80.90 | 62.73 | 79.98 |
| Noise-Taylor | 70% | 57.57 | 75.19 | 57.28 | 73.56 |
| Noise-Taylor | 80% | 55.92 | 67.05 | 55.48 | 67.31 |
| Noise-Taylor | 90% | 55.64 | 58.52 | 55.48 | 58.53 |
