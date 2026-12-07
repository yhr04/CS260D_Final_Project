# Reproduce the experiments

The result tables can be read anywhere. The experiments themselves require the source datasets, a PyTorch environment and, to reproduce the recorded backend, Apple MPS. Commands below are POSIX shell commands. Set `SUP` to the extracted supplement directory or to `results/pruning/followups` in a checkout and `WORK` to an absolute directory with space for the archives and generated runs. Use separate checkouts for the two environments.

## 1. Source and inputs

```sh
export SUP="$PWD"                        # run from the extracted supplement directory
export WORK="$(mktemp -d)"                 # or choose a persistent workspace
mkdir -p "$WORK"
cd "$WORK"
git clone https://github.com/yhr04/CS260D_Final_Project controls
git -C controls checkout --detach cc63ddabcc8c9c61d87ed230f6c5083d0431ea86
git clone --local controls replication
git -C replication checkout --detach cc63ddabcc8c9c61d87ed230f6c5083d0431ea86
cp -R "$SUP/overlay-controls/." controls/
git -C replication apply "$SUP/overlay-replication/tracked-changes.patch"
cp -R "$SUP/overlay-replication/new-files/." replication/
export PYTHONPATH=src
export DENSE="$WORK/dense_aug_seed42.pt"
export WEBFACE="$WORK/webface.zip" VAL="$WORK/val.zip"
export CACHE="$WORK/data-cache" COMPACT="$WORK/compact"
mkdir -p "$CACHE"
curl -fL https://github.com/yhr04/CS260D_Final_Project/releases/download/dense-baselines-seed42/dense_aug_seed42.pt -o "$DENSE"
```

Obtain CASIA-WebFace aligned 112×112 from `yakhyokhuja/webface-112x112` on Kaggle (dataset version ID 10214857) as `$WEBFACE`. Obtain the aligned verification collection from `yakhyokhuja/agedb-30-calfw-cplfw-lfw-aligned-112x112` (version ID 10250443) as `$VAL`. The pinned team's repository README links both datasets. The CASIA archive is SHA-256 `5764fbc446245ce0d30d5a63e32bd7b24878827cfd24f0d04b3d462177e8d5f8`. The checkpoint is `d8248b5dda150101f1b80188ad58d5b9b23977abd1843e58657f0cd5ef001bc3`. The base checkout supplies split, fixed test masks, and original LFW pair labels under `results/`.

For the local MPS follow-ups use Python 3.12.0, torch 2.9.1, torchvision 0.24.1, NumPy 1.26.2, Pillow 12.0.0, scikit-learn 1.3.1, pandas 2.1.1, matplotlib 3.10.7, PyYAML 6.0.1, tqdm 4.66.1, and requests. The two explicit older interpreters below preserve the original CASIA decoder, ROF image processing and archived scoring arithmetic. Check the hash of the generated LFW cache (expected `3bcc706250d5e5f509cacad55d075f3b02d1e86040a1da9f5985e91d21cccabb`). The LFW builder reads the already-aligned team verification archive.

```sh
cd "$WORK/controls"
python -c 'import os; from occprune.data import build_pairs_cache; build_pairs_cache(os.environ["VAL"],os.environ["CACHE"],"lfw")'
```

For byte-identical compact images, set `LEGACY_JPEG_PY` to an interpreter with Pillow 9.4.0 built against libjpeg 9.0, NumPy and requests. Matching the Pillow version alone does not uniquely specify JPEG pixels. Exact data and mask receipts are included. Set `LEGACY_TORCH_PY` to a Python 3.11.5 environment with torch 2.8.0, torchvision 0.23.0, NumPy 1.26.4, scikit-learn 1.5.2, pandas, matplotlib and the team's runtime dependencies. These may be the same interpreter. Use the Python 3.12 environment for commands beginning with plain `python`.

```sh
python scripts/prepare_pixel_shuffle_inputs.py --webface-zip "$WEBFACE" --lfw-cache "$CACHE/pairs_lfw.npz" --decoder-python "$LEGACY_JPEG_PY" --output "$COMPACT"
```

## 2. Pixel-shuffled Taylor

```sh
cd "$WORK/controls"
python scripts/pixel_shuffle_taylor.py --checkpoint "$DENSE" --data "$COMPACT" --device mps --batch 64
python scripts/summarize_pixel_shuffle.py results/pixel_shuffle
```

The preparation and scoring scripts check the checksum of each of the three input sets. All three methods start from the released training-seed-42 weights. Each scoring draw has 1,024 independent gradients and uses the original CosFace labels. The shuffled view permutes RGB triples within each image. For a quick match of the observations themselves, compare the new CSV with `results/pixel_shuffle/per_seed.csv` in this supplement. Execution times depend on local resources. Per-model metadata and masks carry additional checksums.

## 3. Real occlusions

Restore the pinned upstream ROF annotations. This pilot used a fixed, visually screened subset of the photos plus neutral reference images. The cohort CSV records upstream annotation keys and hashes. The pinned ROF annotations supply the source URLs. Restoration verifies each crop; third-party hosts can remove or change images. The bundled pair predictions and summaries remain usable offline if a source disappears.

```sh
cd "$WORK/controls"
git clone https://github.com/ekremerakin/RealWorldOccludedFaces "$WORK/ROF"
git -C "$WORK/ROF" checkout --detach c927509a039ad9e74d15705f1af99a6a7ae7d3b7
export ROF_RESULTS="$WORK/controls/results/pruning/real_occlusion"
mkdir -p "$ROF_RESULTS"
cp "$SUP/results/real_occlusion/"*.csv "$SUP/results/real_occlusion/"*.json "$ROF_RESULTS/"
"$LEGACY_JPEG_PY" scripts/prepare_rof.py "$WORK/ROF" "$WORK/rof-data" --restore "$ROF_RESULTS/cohort.csv"
"$LEGACY_TORCH_PY" scripts/regenerate_rof_masks.py --checkpoint "$DENSE" --data "$COMPACT" --manifest "$ROF_RESULTS/archived_masks.csv" --output results/rof_masks
python scripts/rof_verification.py evaluate --checkpoint "$DENSE" --data "$WORK/rof-data" --protocol "$ROF_RESULTS" --output "$ROF_RESULTS/models" --models "$SUP/results/real_occlusion/models_to_reproduce.csv"
python scripts/summarize_rof.py "$ROF_RESULTS" --require-complete
```

The Taylor masks are the nine `results/pixel_shuffle/seed*/.../mask.npz` files created in step 2. For a masks-only run, pass `--action masks` to that step's scoring script. Independent re-execution produced seven byte-identical archived masks on the original scoring backend. See `regenerated_masks_verified.csv`. The helper recreates magnitude and both normalized-condition rules from the released weights and legacy compact images. It checks each reconstructed packed mask against the archived hash before allowing the evaluator to use it. A mismatch identifies a backend, packaging or arithmetic discrepancy and warrants checking versions. CPU float32 verification uses identical condition-specific five-fold thresholds and frozen pairs for all 17 model variants. To recalculate only the archived seven-row table from its fold-level records offline, copy the archived `results/real_occlusion` directory to a writable scratch directory and run `python "$SUP/overlay-controls/scripts/summarize_rof.py" /path/to/copy --require-complete`.

## 4. Independent training checkpoint

```sh
cd "$WORK/replication"
python -m occprune.jpeg_cache --cache-dir "$CACHE" --source-zip "$WEBFACE"
mkdir -p checkpoints
curl -fL https://github.com/yhr04/CS260D_Final_Project/releases/download/final-project-followups/dense_aug_seed43.pt -o checkpoints/dense_aug_seed43.pt
```

The public seed-43 checkpoint has SHA-256 `c8b254db895e47c64094459ffa7b1a4d1ce20515fac29dd4214500dc204f96e7`. The original evaluation receipts record `f1f7148f45b771a6c9e7379dc6fc15e760f1ee45364ddf277f6891251952f425`. The release replaces the machine-specific cache path in the metadata with `data/cache`. All 127 model and classifier parameter and buffer tensors matched exactly after loading both files.

To repeat training, use a fresh replication checkout with the same cache and run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -u scripts/run_training_replication.py --cache-dir "$CACHE" --training-seed 43 --device mps`. Let the 20 epochs finish before evaluating the selected checkpoint.

Once the weights and cache are available, run the matched evaluation.

```sh
python -u scripts/evaluate_training_replication.py --cache-dir "$CACHE" --reference-checkpoint "$DENSE" --replicate-checkpoint checkpoints/dense_aug_seed43.pt --output results/pruning/training_seed_replication_mps --device mps
```

The evaluator scores both trained models on each of the same three draws. It cross-checks calibration indices, occlusion masks and the split for each matched comparison and writes the per-seed table, summary and paired contrasts. Use the same locally decoded CASIA photos (Pillow 12.0.0 and libjpeg-turbo 3.1.2) and contiguous MPS scoring for both models. The released seed-42 checkpoint was originally trained on CUDA. Differences between trained checkpoints therefore include execution environment as well as training randomization. Conditional paired intervals treat evaluation pairs as the resampling unit and do not estimate population variation across models trained with new seeds.
