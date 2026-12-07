# Pixel-shuffled Taylor calibration

On the four held-out LFW regions, the matched three-seed accuracies were 88.30% for Clean-Taylor, 93.67% for Occ-Taylor, and 59.19% for Pixel-Shuffled Taylor. [Per-region results, paired intervals, and mask overlaps](summary.md) · [Per-seed results](per_seed.csv)

This matched negative control measures how a Taylor ranking changes when scoring photos retain their RGB values and identity labels but lose their spatial arrangement. Within each original CASIA training photo, one independent permutation moves entire RGB triples among the 112 × 112 positions. A PCG64 generator takes its seed from the tuple (504958, scoring seed, original photo index). These images receive no additional occlusion. The clean and square-occluded controls reuse the exact same 1,024 distinct source photos and CosFace targets. The occluded control uses the official saved squares on half B and the official separate random stream on half A.

Each method ranks the mean per-photo absolute first-order contributions, with a separate backward pass for each photo, the backbone and CosFace head in evaluation mode, and no parameter update. Two banks of 512 observations are averaged just as in the primary one-shot experiment. All three methods start from the released training-seed-42 Dense-Aug checkpoint, remove exactly 50% of weights per eligible convolution (19 layers, 5,578,752 nonzeros remaining), and keep the first convolution, embedding and classifier untouched.

LFW evaluation keeps the reference clean, uses the original positive/negative 6,000 pairs and ten folds, calibrates a similarity threshold on the nine complementary folds per condition, and uses identical clean and four held-out region conditions across methods. The primary metric averages the four region accuracies equally. The mirror-flip embedding and checkpoint's inference precision/layout are shared. This run uses Apple MPS, so the matched controls in this directory are the numerical comparators for this experiment. The primary CUDA-based one-shot comparison remains a separate experiment.

## Reproduction

From the team repository base, install the project environment. Use CASIA-WebFace archive version 10214857 and the aligned verification-pair archive version 10250443 from the datasets linked in the repository root README. The released Dense-Aug training-seed-42 weights, LFW cache, and three calibration draws are checked against SHA-256 digests in the runner. To rebuild compact images exactly from the source JPEGs, use Pillow 9.4.0 built against libjpeg 9.0. Alternate RGB decoders can differ at the pixel level even for the same JPEG. The three local calibration sets used in the run already contained the previously verified original RGB bytes. The preparation command accepts an optional separate interpreter with that decoder. The input builder independently reproduced all image and metadata hashes from the source archive for each of the three scoring seeds. A local alias for the LFW input can be produced with the team's existing `occprune.data.build_pairs_cache`.

```sh
PYTHONPATH=src python scripts/prepare_pixel_shuffle_inputs.py \
  --webface-zip /path/to/webface.zip --lfw-cache /path/to/pairs_lfw.npz \
  --decoder-python /path/to/legacy-jpeg-python --output /path/to/official_seed42
PYTHONPATH=src python scripts/pixel_shuffle_taylor.py \
  --checkpoint /path/to/dense_aug_seed42.pt --data /path/to/official_seed42 \
  --device mps --batch 64
python scripts/summarize_pixel_shuffle.py results/pixel_shuffle
```

The runner writes each mask and LFW evaluation atomically. Each method subdirectory contains a packed binary mask and receipt, followed by per-pair similarities, predictions as correctness flags, fold thresholds, per-condition metrics, and environment and input checksums. Similarities can be thresholded using each pair's fold threshold to reconstruct its prediction exactly. The summary verifies every per-pair outcome against the stored thresholds and re-computes the mean from the individual predictions. The intervals resample matched LFW pairs within fold and label, retaining the relationship across scoring seeds and face regions. They condition on the one trained model, observed calibration draws and fitted thresholds.

The control alters face layout and also changes the calibration distribution sharply; its result does not isolate a single causal property of occlusion. RGB histograms and original training targets are retained.
