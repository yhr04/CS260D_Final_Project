# External verification pilot with real face masks and sunglasses

We evaluated the released Dense-Aug training-seed-42 model, and its 50% layerwise one-shot pruning variants, on real neutral, face-mask, and sunglass photos drawn from [Real World Occluded Faces (ROF)](https://github.com/ekremerakin/RealWorldOccludedFaces/tree/c927509a039ad9e74d15705f1af99a6a7ae7d3b7). All conditions use the same 35 labeled people. Each person has one fixed clean reference and distinct probes. The three conditions have different photographs, with naturally varying pose, lighting, image source, and expression. The differences are descriptive external-benchmark results.

## Accuracy (%)

| Model | Neutral | Real mask | Sunglasses |
| --- | ---: | ---: | ---: |
| Dense-Aug (unpruned) | 95.74 | 85.21 | 88.11 |
| Magnitude | 96.68 | 83.37 | 87.59 |
| Clean-Taylor | 92.28 ± 1.43 | 77.72 ± 2.85 | 79.07 ± 2.71 |
| Occ-Taylor | 91.69 ± 3.47 | 78.84 ± 1.86 | 84.16 ± 1.71 |
| OAGP, α=0.5 | 93.41 ± 2.58 | 76.17 ± 2.75 | 81.02 ± 1.44 |
| Condition-Max | 93.63 ± 1.61 | 80.33 ± 2.64 | 83.43 ± 4.34 |
| Pixel-shuffled Taylor | 69.39 ± 1.74 | 52.72 ± 2.28 | 56.26 ± 1.41 |

Gradient-method values show mean ± sample SD across scoring seeds 42–44 on one training checkpoint. Magnitude led the pruned methods on masks and sunglasses, and the direction of the Condition-Max versus Occ-Taylor difference varied between the two occlusions. The pixel-shuffled control scrambles spatial RGB pixel locations in the calibration inputs.

## Cohort and verification protocol

- We pinned the author-supplied URLs, identity labels, and landmarks to commit `c927509a039ad9e74d15705f1af99a6a7ae7d3b7`. The upstream repository lists an MIT license. Third-party source images are not distributed here.
- We prepared crops with Python 3.11.5, NumPy 1.26.4, Pillow 9.4.0, and requests 2.31.0. The release describes 180 identities. We started with the 48 identities with nonempty annotation files for all three categories, sought up to three successfully recovered photographs per identity/category, sorted independently of model scores, and accepted only single annotated faces with usable landmarks. Faces were similarity-aligned from the supplied five landmarks to the standard 112×112 ArcFace template. `retrieval.json` gives counts of failed, missing and ambiguous source records.
- We recovered 347 aligned crops from 593 examined records. Before running recognition, we visually screened the 347 crops for target-condition visibility, unsuitable crops, duplicates, conflicting source labels, and multiple occlusion types. We excluded 48 records in `exclusions.csv` and checked for duplicate source URLs, source pixels, and near-identical aligned crops. Neutral probes and references are distinct photographs. `cohort.csv` gives the author annotation keys and crop/source digests for the final 242 images. Identities follow upstream annotation; person overlap with CASIA-WebFace was not audited.
- We required each retained identity to have two usable neutral photographs and at least one usable real photo of each occlusion type. We assigned the 35 identities to five fixed folds of seven. Within each fold a single neutral reference per identity stays fixed. We paired every probe once with the correct identity and once with a different identity in the same fold, using a fixed cyclic assignment. Neutral / face mask / sunglasses give 118 / 130 / 166 balanced trials respectively. `pairs.csv` is identical for every model. A person's photos and identities used as impostor references stay in that person's fold.
- We used normalized ResNet-18 embeddings with horizontal-flip averaging and cosine similarity in CPU FP32. For each method and condition separately, the accuracy-maximizing threshold was selected on four folds then tested on the remaining fold. We report the unweighted mean of the five test-fold accuracies. The metric estimates verification given in-domain threshold calibration on other ROF identities; it does not test a threshold fixed on LFW.
- `summary.csv` gives percent accuracy and scoring-seed SD in percentage points for gradient methods. Fold ranges are the observed min/max of fold accuracies after averaging over scoring seeds; they are descriptive and are not confidence intervals. `models/` contains fold-level thresholds, numbers of test trials, and paired similarity/prediction records. Model-selection, training and pruning calibration did not use ROF. The small recovered cohort and shared references limit precision. Accuracy differences do not isolate causal effects of putting on glasses or a face mask.

## Reproduction

From the code repository root with the team's PyTorch environment:

1. Clone the [ROF upstream annotation repository](https://github.com/ekremerakin/RealWorldOccludedFaces), check out the pinned revision, and set `ROF_SOURCE` to that checkout. Set `ROF_DATA` to a local cache directory and `ROF_RESULTS=results/pruning/real_occlusion`.
2. Restore exactly the listed cohort, including pixel checks. If a publisher has changed or removed an original URL, restoration reports the affected IDs. The saved pair-level outputs can still be analyzed without any photos.

   ```sh
   python scripts/prepare_rof.py "$ROF_SOURCE" "$ROF_DATA" --restore "$ROF_RESULTS/cohort.csv"
   ```

3. Evaluate a frozen model. `DENSE` is the project's published Dense-Aug checkpoint (SHA-256 in every model receipt). For a pruned model pass `--mask FILE --name METHOD_sSEED`; FILE contains one packed uint8 keep-mask per named convolutional layer. Omit the mask for the dense reference. Each 50% mask retains 5,578,752 non-stem convolution weights. The experiment uses the group's archived MPS OAGP/Condition-Max masks from scoring seeds 42–44 and matched calibration-photo budgets, plus Taylor control masks. The code checks every layer's count before evaluation.

   ```sh
   PYTHONPATH=src python scripts/rof_verification.py evaluate --checkpoint "$DENSE" --data "$ROF_DATA" --protocol "$ROF_RESULTS" --output "$ROF_RESULTS/models" --name dense
   python scripts/summarize_rof.py "$ROF_RESULTS"
   ```

Reference: M. E. Erakın, U. Demir, and H. K. Ekenel, “On Recognizing Occluded Faces in the Wild,” BIOSIG, 2021.
