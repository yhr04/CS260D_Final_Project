# LFW verification after one-shot pruning at 50% sparsity

Entries give the mean accuracy (%) and sample standard deviation in percentage points over three scoring seeds (42, 43, 44). All scoring and evaluation used a single training-seed-42 checkpoint on MPS.

| Scoring method | Clean probe | Eyes | Mouth + nose | Upper half | Lower half | Four-region mean |
|---|---:|---:|---:|---:|---:|---:|
| Clean-Taylor | 97.44 ± 0.24 | 90.72 ± 1.14 | 90.86 ± 0.63 | 86.08 ± 0.34 | 85.56 ± 0.67 | 88.30 ± 0.68 |
| Occ-Taylor | 97.81 ± 0.19 | 95.36 ± 0.07 | 94.42 ± 0.26 | 91.13 ± 0.14 | 93.78 ± 0.12 | 93.67 ± 0.05 |
| Pixel-Shuffled Taylor | 77.64 ± 1.53 | 64.86 ± 1.71 | 56.54 ± 0.45 | 61.22 ± 0.53 | 54.13 ± 0.14 | 59.19 ± 0.68 |

Paired differences in the four-region mean (percentage points)

| Comparison | Pixel-Shuffled minus comparator | Conditional 95% CI |
|---|---:|---:|
| Pixel-Shuffled vs Clean-Taylor | -29.12 | [-30.25, -27.98] |
| Pixel-Shuffled vs Occ-Taylor | -34.49 | [-35.54, -33.39] |

CIs use 2,000 paired LFW bootstrap draws, stratified by fold and match label. Folds, thresholds, scoring draws and the training checkpoint are fixed.

Retained-weight set Jaccard similarity averaged over scoring draws

| Pair of rankings | Mean pooled Jaccard |
|---|---:|
| Clean-Taylor / Occ-Taylor | 0.887 |
| Pixel-Shuffled Taylor / Clean-Taylor | 0.410 |
| Pixel-Shuffled Taylor / Occ-Taylor | 0.413 |
