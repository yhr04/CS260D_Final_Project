# Real occlusions (ROF): sparsity, BN refresh and fine-tuning

Accuracy (%) on 376 frozen ROF pairs (neutral 105, masked 119, sunglasses 152); 38 pairs of the pilot were dropped because a source photo changed or disappeared. Thresholds are fit on four identity-held-out folds and tested on the fifth; values are the mean of the five test folds, then the mean (± SD) over scoring seeds 42–44. With 20–30 test pairs per fold, one flipped pair moves a fold by 3–5 points, so accuracy differences of 1–3 points are within noise. AUC is the threshold-free ROC area over all pairs of the condition and is the more stable basis for comparing methods.

| Method | Sparsity | Stage | Neutral acc | Mask acc | Sunglasses acc | Neutral AUC | Mask AUC | Sunglasses AUC |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Dense-Aug (unpruned) | — | one-shot | 94.37 | 85.04 | 90.76 | 99.35 | 94.69 | 96.87 |
| Dense-Aug (unpruned) | — | BN refresh | 94.37 | 85.16 | 88.89 | 99.46 | 94.38 | 96.81 |
| Random | 50% | one-shot | 51.68 ± 6.52 | 50.31 ± 3.33 | 52.16 ± 4.13 | 61.50 ± 1.38 | 55.19 ± 5.11 | 58.90 ± 3.60 |
| Magnitude | 50% | one-shot | 97.20 | 81.73 | 85.09 | 99.82 | 93.47 | 96.54 |
| Clean-Taylor | 50% | one-shot | 90.77 ± 3.76 | 77.65 ± 3.33 | 79.33 ± 1.03 | 98.16 ± 0.51 | 88.52 ± 1.60 | 87.35 ± 2.69 |
| Occ-Taylor | 50% | one-shot | 89.50 ± 2.43 | 78.53 ± 2.21 | 81.68 ± 2.44 | 98.45 ± 0.21 | 89.34 ± 1.41 | 90.89 ± 0.42 |
| Mixed-Taylor | 50% | one-shot | 92.97 ± 1.90 | 80.71 ± 3.70 | 82.82 ± 1.38 | 98.54 ± 0.13 | 89.74 ± 1.07 | 91.00 ± 0.18 |
| OAGP (α = 0.5) | 50% | one-shot | 92.63 ± 1.56 | 78.32 ± 2.90 | 81.75 ± 1.17 | 98.60 ± 0.04 | 89.79 ± 0.71 | 90.53 ± 0.19 |
| Condition-Max | 50% | one-shot | 91.38 ± 2.81 | 79.01 ± 1.45 | 82.27 ± 3.25 | 98.62 ± 0.17 | 90.46 ± 0.10 | 90.96 ± 0.23 |
| Shuffled-Taylor | 50% | one-shot | 68.39 ± 6.97 | 52.81 ± 2.01 | 52.40 ± 3.48 | 77.19 ± 2.23 | 54.50 ± 0.36 | 53.65 ± 1.48 |
| Noise-Taylor | 50% | one-shot | 77.60 ± 0.83 | 51.26 ± 0.77 | 53.25 ± 5.47 | 82.55 ± 1.13 | 53.84 ± 0.51 | 56.31 ± 0.75 |
| Random | 50% | BN refresh | 84.48 ± 1.60 | 67.19 ± 4.55 | 68.23 ± 4.34 | 90.15 ± 1.83 | 76.15 ± 5.87 | 75.20 ± 1.56 |
| Magnitude | 50% | BN refresh | 94.32 | 81.67 | 86.64 | 99.17 | 92.71 | 96.26 |
| Clean-Taylor | 50% | BN refresh | 92.23 ± 1.02 | 77.33 ± 2.32 | 82.76 ± 2.11 | 97.58 ± 0.27 | 91.28 ± 0.31 | 89.97 ± 1.30 |
| Occ-Taylor | 50% | BN refresh | 92.24 ± 0.58 | 83.01 ± 1.61 | 84.69 ± 1.85 | 97.40 ± 0.60 | 92.98 ± 0.41 | 90.95 ± 0.22 |
| Mixed-Taylor | 50% | BN refresh | 93.15 ± 0.58 | 84.30 ± 0.42 | 84.98 ± 0.87 | 97.47 ± 0.40 | 92.82 ± 0.33 | 91.52 ± 0.94 |
| OAGP (α = 0.5) | 50% | BN refresh | 91.60 ± 1.54 | 82.51 ± 3.08 | 84.29 ± 0.58 | 97.59 ± 0.40 | 92.50 ± 0.14 | 91.27 ± 0.66 |
| Condition-Max | 50% | BN refresh | 93.49 ± 1.00 | 84.38 ± 1.54 | 84.93 ± 2.32 | 97.75 ± 0.54 | 92.99 ± 0.20 | 91.32 ± 0.82 |
| Shuffled-Taylor | 50% | BN refresh | 86.88 ± 0.53 | 68.85 ± 5.50 | 74.54 ± 3.51 | 95.39 ± 0.95 | 80.14 ± 0.72 | 83.71 ± 0.61 |
| Noise-Taylor | 50% | BN refresh | 93.49 ± 2.36 | 75.31 ± 4.30 | 79.56 ± 0.68 | 98.71 ± 0.27 | 82.89 ± 0.84 | 87.27 ± 0.37 |
| Random | 70% | one-shot | 51.46 ± 1.80 | 50.62 ± 3.90 | 51.51 ± 3.57 | 54.61 ± 4.91 | 51.17 ± 5.84 | 55.66 ± 0.99 |
| Magnitude | 70% | one-shot | 91.43 | 73.40 | 72.43 | 97.61 | 80.56 | 85.89 |
| Clean-Taylor | 70% | one-shot | 67.43 ± 1.80 | 51.72 ± 4.08 | 61.72 ± 2.26 | 73.44 ± 3.95 | 55.16 ± 2.51 | 59.20 ± 0.35 |
| Occ-Taylor | 70% | one-shot | 70.59 ± 2.41 | 53.80 ± 3.72 | 58.71 ± 5.48 | 76.75 ± 2.66 | 56.37 ± 0.79 | 61.50 ± 2.93 |
| Mixed-Taylor | 70% | one-shot | 66.15 ± 4.24 | 51.71 ± 3.81 | 57.47 ± 2.79 | 74.81 ± 2.11 | 55.41 ± 1.87 | 60.32 ± 1.64 |
| OAGP (α = 0.5) | 70% | one-shot | 65.56 ± 4.89 | 56.19 ± 2.36 | 58.74 ± 1.62 | 73.69 ± 0.42 | 56.29 ± 0.94 | 60.57 ± 0.47 |
| Condition-Max | 70% | one-shot | 66.64 ± 3.45 | 55.00 ± 4.64 | 56.79 ± 2.72 | 74.14 ± 0.68 | 55.40 ± 1.32 | 58.72 ± 1.49 |
| Shuffled-Taylor | 70% | one-shot | 65.36 ± 2.64 | 57.62 ± 0.97 | 51.84 ± 4.22 | 71.88 ± 1.74 | 57.02 ± 1.07 | 56.92 ± 1.66 |
| Noise-Taylor | 70% | one-shot | 64.82 ± 2.06 | 50.86 ± 3.58 | 49.11 ± 1.07 | 73.91 ± 1.98 | 52.11 ± 0.09 | 53.37 ± 1.55 |
| Random | 70% | BN refresh | 59.61 ± 6.93 | 58.04 ± 6.08 | 57.10 ± 5.82 | 65.19 ± 2.92 | 58.89 ± 9.99 | 58.34 ± 8.47 |
| Magnitude | 70% | BN refresh | 95.32 | 77.15 | 80.98 | 97.21 | 90.71 | 92.26 |
| Clean-Taylor | 70% | BN refresh | 84.22 ± 2.74 | 81.03 ± 4.59 | 73.51 ± 3.06 | 91.76 ± 1.69 | 86.90 ± 1.63 | 78.72 ± 2.14 |
| Occ-Taylor | 70% | BN refresh | 84.40 ± 3.92 | 75.66 ± 2.39 | 74.39 ± 4.28 | 91.65 ± 0.91 | 84.67 ± 0.64 | 81.51 ± 1.47 |
| Mixed-Taylor | 70% | BN refresh | 86.68 ± 1.74 | 77.86 ± 5.02 | 77.43 ± 1.05 | 91.22 ± 0.99 | 84.25 ± 1.85 | 82.52 ± 1.87 |
| OAGP (α = 0.5) | 70% | BN refresh | 83.07 ± 4.62 | 78.51 ± 1.21 | 77.00 ± 2.01 | 90.38 ± 1.16 | 85.57 ± 1.07 | 82.75 ± 2.04 |
| Condition-Max | 70% | BN refresh | 87.86 ± 0.66 | 75.04 ± 1.28 | 74.75 ± 1.46 | 90.90 ± 1.32 | 84.86 ± 1.03 | 82.15 ± 2.38 |
| Shuffled-Taylor | 70% | BN refresh | 78.80 ± 1.35 | 64.50 ± 6.08 | 69.14 ± 3.19 | 88.20 ± 0.52 | 73.32 ± 2.77 | 73.69 ± 1.93 |
| Noise-Taylor | 70% | BN refresh | 79.60 ± 2.33 | 62.21 ± 3.44 | 68.67 ± 0.61 | 89.13 ± 0.92 | 71.98 ± 1.00 | 75.27 ± 0.37 |
| Magnitude | 70% | 1-epoch fine-tune | 95.37 | 81.18 | 91.15 | 99.24 | 93.47 | 95.84 |
| Clean-Taylor | 70% | 1-epoch fine-tune | 95.10 ± 2.43 | 78.31 ± 1.71 | 87.63 ± 1.22 | 99.31 ± 0.13 | 92.39 ± 0.14 | 95.86 ± 0.09 |
| Occ-Taylor | 70% | 1-epoch fine-tune | 96.37 ± 0.00 | 78.77 ± 0.86 | 88.04 ± 3.62 | 99.33 ± 0.18 | 93.19 ± 0.39 | 96.09 ± 0.51 |
| Condition-Max | 70% | 1-epoch fine-tune | 94.80 ± 2.48 | 78.71 ± 0.49 | 87.27 ± 0.66 | 99.40 ± 0.04 | 93.00 ± 0.30 | 95.67 ± 0.04 |
