# CS260D · Reproducibility supplement

Three follow-ups to the occlusion-robust face verification pruning study. Primary metric on LFW is same/different accuracy averaged equally over eye, mouth–nose, upper-half and lower-half probe occlusions. Results refer to 50% layerwise one-shot weight pruning outside the first convolution.

| Follow-up | Evidence | Offline files |
| --- | --- | --- |
| Taylor calibration control | On the released checkpoint, clean, occluded and pixel-shuffled calibration produced 88.30%, 93.67% and 59.19% four-region accuracy. Each comparison used the same source photos and labels. | [Table and paired intervals](results/pixel_shuffle/summary.md) · [Three scoring draws](results/pixel_shuffle/per_seed.csv) |
| Real occlusion transfer | On the 35-person ROF subset, magnitude reached 83.37% on real face masks and 87.59% on sunglasses. Condition-Max reached 80.33% and 83.43%. Results use five identity-held-out folds. | [Study and limitations](results/real_occlusion/README.md) · [All seven methods](results/real_occlusion/summary.csv) · [Fold and pair outcomes](results/real_occlusion/models/) |
| Independent training checkpoint | Magnitude led the seven pruned models on both checkpoints (94.93% and 94.98%). Condition-Max exceeded equal weighting on both and stayed within 0.11 percentage points of Occ-Taylor. | [Methods on both checkpoints](results/training_seed/summary.csv) · [Paired differences](results/training_seed/paired_contrasts.csv) |

[Reproduction steps](REPRODUCE.md) cover source data, environments, rebuilding every mask, and running the matched training and evaluation. Both code overlays use the team repository [at commit cc63dda](https://github.com/yhr04/CS260D_Final_Project/tree/cc63ddabcc8c9c61d87ed230f6c5083d0431ea86). The protocol for real photos uses an independently pinned [ROF revision](https://github.com/ekremerakin/RealWorldOccludedFaces/tree/c927509a039ad9e74d15705f1af99a6a7ae7d3b7). The per-run receipts and SHA256SUMS identify the precise inputs and code. Photos, model weights and intermediate tensors are retrieved or generated separately.
