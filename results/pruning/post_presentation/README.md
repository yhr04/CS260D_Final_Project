# Post-presentation follow-ups

After the in-class presentation the TA suggested three checks:

1. score weights with **random images** as a control, next to clean and occluded photos;
2. repeat the **BatchNorm (BN) refresh** several times to see whether its effect is stable;
3. test further on **real occlusions**.

This page reports all three. The same Dense-Aug model and pruning pipeline as the final report are used: ResNet-18 + CosFace trained on CASIA-WebFace with random square occlusions, unstructured layerwise one-shot pruning of the 19 non-stem convolutions, 1,024 calibration photos per gradient method (two halves of 512), and scoring seeds 42–44.

On LFW, the metric is verification accuracy averaged equally over the four held-out probe occlusions: eyes, mouth + nose, upper half and lower half. On the real-occlusion set (ROF), methods are compared mainly by ROC AUC.

| Question | Short answer |
|---|---|
| Does scoring with random images work as well as real photos? | No. Images with shuffled pixels or Gaussian noise give 59–62% one-shot at 50% sparsity, close to random pruning (57%), against 88% for clean photos and 94% for occluded photos. After a BN refresh they stay 3–6 points below Clean-Taylor up to 70% sparsity. |
| Is the BN refresh stable across photo draws? | Yes. Across 5 independent draws of 2,048 photos, accuracy varies by at most 0.33 pp (SD) and 0.95 pp (range). Every ranking claim at 50–70% sparsity holds in all 15 (scoring seed × draw) cells. |
| Do the conclusions hold on a second training run? | Yes. On the seed-43 checkpoint, Magnitude stays best and Occ-Taylor beats Clean-Taylor in every cell at 50–80% after the refresh. |
| Do they hold on real masks and sunglasses? | Mostly, on both checkpoints. Magnitude is the best pruned model in almost every setting and stays within 1.5 AUC points of the unpruned model at 50%. Up to 50% sparsity, occluded photos beat clean photos for Taylor scoring, by up to 3.5 points on checkpoint 42 and under 1 point on checkpoint 43. At 70% after the BN refresh, Clean-Taylor is ahead on masks on checkpoint 42 but not on checkpoint 43. After one epoch of fine-tuning, the four fine-tuned methods are within 2.3 AUC points of the unpruned model. |

## 1. Random-image Taylor controls

Two controls are added to the seven pruning methods. Each is computed exactly like Clean-Taylor: same 1,024 CASIA photos (two halves of 512), same labels, same gradient criterion. Only the pixels change.

- **Shuffled-Taylor:** each photo's pixel positions are randomly permuted, with the three RGB values of a pixel kept together. Colour statistics stay the same, but the face layout is destroyed.
- **Noise-Taylor:** each photo is replaced with Gaussian noise that matches its per-channel mean and SD.

Every photo gets its own random stream, derived from the scoring seed and the photo index, so both controls are reproducible.

![LFW accuracy across sparsity for each scoring method, one-shot and after the BN refresh](lfw_controls_bn_refresh.png)

LFW four-region accuracy (%) on training checkpoint 42 (mean over scoring seeds 42–44; BN values are averaged over 5 draws):

| Method | 50% one-shot | 50% BN | 60% BN | 70% BN | 80% BN | 90% BN |
|---|---:|---:|---:|---:|---:|---:|
| Random | 56.93 | 78.16 | 67.47 | 57.68 | 52.55 | 51.20 |
| Clean-Taylor | 88.19 | 90.54 | 87.00 | 78.26 | 58.19 | 50.09 |
| Occ-Taylor | 93.73 | 92.56 | 89.80 | 83.27 | 64.30 | 50.78 |
| Shuffled-Taylor | 59.18 | 85.61 | 81.48 | 75.02 | 67.81 | 57.45 |
| Noise-Taylor | 61.50 | 84.47 | 80.73 | 75.02 | 66.94 | 58.54 |

What this shows:

- **The content of the scoring photos matters.** Right after pruning, both controls barely beat random pruning (59–62% vs 57%). With real faces the same criterion reaches 88–94%.
- **The BN refresh repairs much of the damage,** but at 50–70% sparsity the controls stay 3–6 points below Clean-Taylor and 7–9 points below Occ-Taylor, and they are below Clean-Taylor in every (scoring seed × BN draw) cell.
- **At 80–90% sparsity after the refresh, the controls rank above every photo-scored Taylor method.** At this level all Taylor variants have already collapsed (58–64% at 80%, near chance at 90%). The controls degrade more slowly, presumably because their scores are less concentrated on a few layers. Neither family is usable at these sparsities: Magnitude reaches 88.6% at 80%.

The claim "real photos beat random images" therefore holds in the useful range of 50–70% sparsity, and not beyond it.

## 2. Repeated BN refresh

The BN refresh re-estimates every BatchNorm mean and variance on 2,048 augmented CASIA training photos, with the weights fixed. In the final report it used one photo draw.

Here it is repeated with 5 independent draws (seeds 42, 1042, 2042, 3042 and 4042) for every method, sparsity and scoring seed on checkpoint 42. That is 9 methods × 5 sparsities × 3 scoring seeds × 5 draws = 675 refreshed models. Draw 42 reproduces the original refresh exactly.

- **Variation across draws is small.** Within a scoring seed, the SD across draws is 0.03–0.33 pp, and the largest max − min is 0.95 pp (Occ-Taylor at 80%). The mean over draws differs from the original single draw by at most 0.24 pp.
- **Every ranking claim is stable.** The table counts the (scoring seed × draw) cells in which each ordering holds after the refresh:

| Sparsity | Magnitude highest | Occ-Taylor > Clean-Taylor | Condition-Max > OAGP | Shuffled < Clean | Noise < Clean |
|---:|---:|---:|---:|---:|---:|
| 50% | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 |
| 60% | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 |
| 70% | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 |
| 80% | 15/15 | 15/15 | 15/15 | 0/15 | 0/15 |
| 90% | 15/15 | 14/15 | 5/15 | 0/15 | 0/15 |

The Occ-Taylor − Clean-Taylor gap after the refresh is +2.0, +2.8, +5.0 and +6.1 pp at 50–80% sparsity; its smallest value over the 15 cells is +1.7, +2.5, +4.4 and +5.1 pp. Differences between Condition-Max and Occ-Taylor (−0.16 to +0.19 pp on average) are within draw-to-draw noise.

## 3. Second training checkpoint (seed 43)

The team's independently trained Dense-Aug checkpoint (training seed 43, same data split) is run through the full sparsity grid. This covers all 9 methods at 50–90%, one-shot and after the BN refresh (original draw only), with scoring seeds 42–44. Previously only 50% one-shot had been evaluated for this checkpoint.

| Method | 50% one-shot (42 / 43) | 50% BN (42 / 43) | 70% BN (42 / 43) | 80% BN (42 / 43) |
|---|---:|---:|---:|---:|
| Dense-Aug (unpruned) | 95.66 / 95.83 | | | |
| Magnitude | 94.93 / 94.99 | 95.10 / 95.20 | 92.84 / 92.76 | 88.57 / 88.99 |
| Clean-Taylor | 88.19 / 90.20 | 90.49 / 91.21 | 78.15 / 79.47 | 58.04 / 58.36 |
| Occ-Taylor | 93.73 / 93.77 | 92.58 / 92.51 | 83.10 / 82.31 | 64.23 / 60.68 |
| Condition-Max | 93.76 / 93.58 | 92.44 / 92.46 | 83.07 / 83.13 | 64.34 / 61.52 |
| Shuffled-Taylor | 59.18 / 65.62 | 85.64 / 85.87 | 75.06 / 77.21 | 67.65 / 67.87 |
| Noise-Taylor | 61.50 / 70.26 | 84.53 / 85.03 | 75.19 / 73.56 | 67.05 / 67.31 |

All three main findings replicate on the second checkpoint:

- **Magnitude is the best pruned model** at every sparsity.
- **Occ-Taylor beats Clean-Taylor in every cell** at 50–80% after the refresh: +1.3, +1.4, +2.8 and +2.3 pp at 50–80%. One-shot the gap is +3.6 pp at 50%, which matches the team's earlier +3.56.
- **Condition-Max and Occ-Taylor are close.** Condition-Max is ahead by 0.3–0.8 pp at 60–80% on this checkpoint, but on checkpoint 42 the two are tied, so the project does not claim an advantage for Condition-Max.

The random-image controls behave the same way as on checkpoint 42.

## 4. Real occlusions (ROF)

The team's pilot used a frozen 35-person subset of [Real World Occluded Faces](https://github.com/ekremerakin/RealWorldOccludedFaces) (pinned at revision c927509a). The subset pairs a neutral reference photo with a probe showing a real face mask, sunglasses, or no occlusion. That pilot covered seven methods at 50% one-shot only.

The extension adds:

- the two random-image controls;
- 70% sparsity;
- the BN refresh;
- one epoch of fine-tuning at 70% for Magnitude, Clean-Taylor, Occ-Taylor and Condition-Max;
- ROC AUC.

All of this is run on both training checkpoints (42 and 43), each with scoring seeds 42–44, which gives 112 evaluated models per checkpoint. Pruning masks are computed exactly as in the LFW grid.

**Restoring the photos.** The cohort is re-downloaded from the published URLs. 238 of 242 photos have the recorded source bytes. Only 28 of them decode to the recorded crop pixels, because the local libjpeg differs from the original one. The other 210 come from identical files but differ by decoder rounding.

Two photos changed at the source and two are no longer available, so the 38 pairs that use them are dropped. That leaves 376 of 414 pairs: 105 neutral, 119 mask and 152 sunglasses. The status of every photo is in [`restore_log.csv`](../rof_extended/restore_log.csv).

Because the pair set is smaller, numbers here should be compared with each other, not with the pilot table.

**Why AUC.** Accuracy follows the pilot protocol. Thresholds are fit on four identity-held-out folds and tested on the fifth. Each test fold has only 20–30 pairs, so one flipped pair moves fold accuracy by 3–5 points.

Re-running the pilot's own models on the restored photos reproduces their similarity scores (correlation 0.9998). Even so, fold accuracy shifts by up to 2.6 points. AUC is threshold-free and is used to compare methods.

![ROF AUC on real masks and sunglasses for each method and setting](rof_auc.png)

The figure shows checkpoint 42. ROC AUC (%), real masks / real sunglasses, mean over scoring seeds 42–44 (Magnitude is deterministic and is run once).

Checkpoint 42:

| Method | 50% one-shot | 50% BN | 70% one-shot | 70% BN | 70% fine-tuned |
|---|---:|---:|---:|---:|---:|
| Dense-Aug (unpruned) | 94.69 / 96.87 | | | | |
| Random | 55.19 / 58.90 | 76.15 / 75.20 | 51.17 / 55.66 | 58.89 / 58.34 | |
| Magnitude | **93.47 / 96.54** | 92.71 / **96.26** | **80.56 / 85.89** | **90.71 / 92.26** | **93.47** / 95.84 |
| Clean-Taylor | 88.52 / 87.35 | 91.28 / 89.97 | 55.16 / 59.20 | 86.90 / 78.72 | 92.39 / 95.86 |
| Occ-Taylor | 89.34 / 90.89 | 92.98 / 90.95 | 56.37 / 61.50 | 84.67 / 81.51 | 93.19 / **96.09** |
| Mixed-Taylor | 89.74 / 91.00 | 92.82 / 91.52 | 55.41 / 60.32 | 84.25 / 82.52 | |
| OAGP (α = 0.5) | 89.79 / 90.53 | 92.50 / 91.27 | 56.29 / 60.57 | 85.57 / 82.75 | |
| Condition-Max | 90.46 / 90.96 | **92.99** / 91.32 | 55.40 / 58.72 | 84.86 / 82.15 | 93.00 / 95.67 |
| Shuffled-Taylor | 54.50 / 53.65 | 80.14 / 83.71 | 57.02 / 56.92 | 73.32 / 73.69 | |
| Noise-Taylor | 53.84 / 56.31 | 82.89 / 87.27 | 52.11 / 53.37 | 71.98 / 75.27 | |

Checkpoint 43:

| Method | 50% one-shot | 50% BN | 70% one-shot | 70% BN | 70% fine-tuned |
|---|---:|---:|---:|---:|---:|
| Dense-Aug (unpruned) | 95.79 / 97.71 | | | | |
| Random | 57.40 / 58.40 | 76.47 / 78.44 | 56.87 / 58.88 | 59.93 / 52.52 | |
| Magnitude | **94.32 / 96.92** | **95.42 / 97.61** | **73.11 / 83.01** | **91.75 / 93.78** | **94.52 / 97.19** |
| Clean-Taylor | 90.33 / 92.65 | 93.49 / 92.82 | 65.16 / 60.00 | 84.60 / 78.27 | 93.79 / 96.73 |
| Occ-Taylor | 91.20 / 93.24 | 93.58 / 93.30 | 63.91 / 61.84 | 86.03 / 81.74 | 93.98 / 97.17 |
| Mixed-Taylor | 91.24 / 92.64 | 93.31 / 93.37 | 64.97 / 60.65 | 85.09 / 80.36 | |
| OAGP (α = 0.5) | 91.36 / 92.84 | 93.53 / 93.42 | 64.35 / 59.80 | 84.71 / 80.28 | |
| Condition-Max | 91.86 / 93.47 | 93.64 / 94.08 | 63.58 / 60.70 | 85.56 / 81.62 | 93.98 / 97.16 |
| Shuffled-Taylor | 56.57 / 65.58 | 82.81 / 88.19 | 57.17 / 54.46 | 75.26 / 78.00 | |
| Noise-Taylor | 58.29 / 73.31 | 83.23 / 88.95 | 51.21 / 56.55 | 72.61 / 78.83 | |

Occ-Taylor − Clean-Taylor AUC gap, per scoring seed (42 / 43 / 44):

| Setting | Ckpt 42 masks | Ckpt 42 sunglasses | Ckpt 43 masks | Ckpt 43 sunglasses |
|---|---|---|---|---|
| 50% one-shot | +1.9 / +0.9 / −0.4 | +3.8 / +6.3 / +0.6 | +1.8 / +0.3 / +0.4 | +0.3 / +1.7 / −0.2 |
| 50% BN refresh | +1.6 / +1.8 / +1.8 | −0.1 / +2.1 / +0.9 | +0.5 / +0.1 / −0.4 | +0.3 / +1.0 / +0.2 |
| 70% BN refresh | −3.8 / +0.3 / −3.2 | −0.7 / +4.4 / +4.7 | +1.6 / +2.5 / +0.2 | +3.4 / +6.4 / +0.6 |
| 70% fine-tuned | +0.3 / +1.0 / +1.0 | +0.5 / +0.5 / −0.3 | +0.3 / −0.4 / +0.7 | +0.5 / +0.3 / +0.5 |

What this shows:

- **The LFW picture largely transfers to real occlusions.** Without fine-tuning, Magnitude is the best pruned model in every setting on checkpoint 43, and in every setting but one on checkpoint 42 (on masks at 50% after the BN refresh, four Taylor variants are 0.1–0.3 AUC points ahead of it). At 50% it stays within 1.5 AUC points of the unpruned model on masks and within 0.8 on sunglasses, on both checkpoints.
- **Occluded scoring photos help a little up to 50% sparsity.** At 50%, Occ-Taylor beats Clean-Taylor on average on both conditions, one-shot and after the BN refresh, on both checkpoints. The gaps are clearest on checkpoint 42 (sunglasses one-shot +3.5, masks after the refresh +1.7 with all three seeds positive). On checkpoint 43 they are under 1 AUC point, and Mixed-Taylor falls 0.01–0.2 below Clean-Taylor in two of the four cells.
- **Real photos beat random images, as on LFW.** One-shot at 50%, both random-image controls are near chance on masks (54–58 AUC) on both checkpoints. On checkpoint 43, Noise-Taylor reaches 73.3 on sunglasses, still 19 points below Clean-Taylor. After the refresh at 50%, the controls stay 8–11 points below Clean-Taylor on masks and 3–6 points on sunglasses. At 70% after the refresh they are at least 9 points below every real-face Taylor variant on masks. On sunglasses, checkpoint 43's Noise-Taylor (78.8) is 0.6 above Clean-Taylor but below the other occlusion-aware variants.
- **The 70% counter-example does not repeat on the second checkpoint.** On checkpoint 42 after the BN refresh, Clean-Taylor (86.9) is ahead of Occ-Taylor (84.7) on masks, with two of three seeds below −3 points. On checkpoint 43, Occ-Taylor is ahead on masks for all three seeds (+1.4 on average) and on sunglasses (+3.5). The checkpoint-42 result is therefore not a general failure of square-occlusion scoring on real masks, but the evidence (119 mask pairs from 35 people) is limited either way.
- **One epoch of fine-tuning removes most differences.** At 70%, the four fine-tuned models reach 92.4–93.5 AUC on masks and 95.7–96.1 on sunglasses on checkpoint 42 (within 2.3 and 1.2 points of the unpruned model). On checkpoint 43 they reach 93.8–94.5 and 96.7–97.2 (within 2.0 and 1.0 points). Occ-Taylor's lead over Clean-Taylor on masks is +0.8 on checkpoint 42 and +0.2 on checkpoint 43. This matches LFW, where all non-random fine-tuned models land within 0.2 pp of each other at 70%.

Limitations: the set covers 35 identities, uses two training checkpoints, and has fewer pairs than the pilot. The CASIA training data contains no real masks or sunglasses.

## Reproduce

Commands are run from the repository root with the project environment. A full LFW grid takes about 60 min per scoring seed with 5 BN draws, or about 25 min with 1 draw, on an RTX 3070 Ti Laptop GPU.

```bash
# 1–2. Checkpoint 42: 9 methods, 50–90%, BN refresh with 5 draws (one run per scoring seed 42, 43, 44)
PYTHONPATH=src python -m occprune.prune_run --checkpoint checkpoints/dense_aug_seed42.pt \
    --output results/pruning/runs/bnrepeat_grid_score42 --scoring-seed 42 \
    --methods random magnitude clean_taylor occ_taylor mixed_taylor oagp oagp_max shuffled_taylor noise_taylor \
    --sparsity 0.5 0.6 0.7 0.8 0.9 --test-set lfw --bn-recal 2048 --bn-recal-draws 5 --no-save-banks --no-save-masks
# 3. Checkpoint 43: same flags with --checkpoint checkpoints/dense_aug_seed43.pt --bn-recal-draws 1,
#    output results/pruning/runs/train43_bnrecal_grid_score{42,43,44}
python scripts/summarize_bn_repeats.py --runs results/pruning/runs/bnrepeat_grid_score4* \
    results/pruning/runs/train43_bnrecal_grid_score4* --output results/pruning/bnrepeat_grid

# 4. ROF: restore the frozen cohort (needs the ROF repository at c927509a in data/rof/upstream), then evaluate
python scripts/rof_restore_relaxed.py data/rof/upstream data/rof/data results/pruning/followups/results/real_occlusion/cohort.csv
python scripts/rof_extended.py run --checkpoint checkpoints/dense_aug_seed42.pt --output results/pruning/rof_extended --fine-tune
python scripts/rof_extended.py run --checkpoint checkpoints/dense_aug_seed43.pt --output results/pruning/rof_extended --fine-tune
python scripts/rof_extended.py summarize --output results/pruning/rof_extended

python scripts/plot_post_presentation.py
```

The seed-43 checkpoint is published with the [follow-up release](https://github.com/yhr04/CS260D_Final_Project/releases/tag/final-project-followups). `prune_run` reads its `split_seed` metadata, so it uses the seed-42 data split and validation masks.

Per-pair similarity files of the new LFW runs (24–72 MB each) are not committed. Every metric above is in each run's `result.json`.

## Files

| Path | Contents |
|---|---|
| [`../bnrepeat_grid/summary.md`](../bnrepeat_grid/summary.md) | All methods × sparsities for both checkpoints: one-shot, BN refresh, draw SD and range, ranking counts |
| [`../bnrepeat_grid/metrics_long.csv`](../bnrepeat_grid/metrics_long.csv) | One row per checkpoint × scoring seed × method × sparsity × stage × BN draw |
| [`../rof_extended/summary.md`](../rof_extended/summary.md) | ROF accuracy and AUC for every method, sparsity and stage |
| [`../rof_extended/models/`](../rof_extended/models/) | Per-model fold accuracies, AUC and pair similarities |
| [`../rof_extended/restore_log.csv`](../rof_extended/restore_log.csv) | Restore status of every ROF photo |
| `../runs/bnrepeat_grid_score4*/`, `../runs/train43_bnrecal_grid_score4*/` | Raw `prune_run` outputs |
