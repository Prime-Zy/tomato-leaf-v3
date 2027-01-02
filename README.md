# Tomato Leaf v3

An attempt to raise the accuracy of the general tomato leaf disease model without changing its
training data, backbones, model size or training hyperparameters.

This is separate from the [original v2.0 repository](https://github.com/Ziad-irl/tomato-leaf-disease-classification),
which is only read (pinned to commit `e43132e`) and never changed.

## PlantDoc scores below are inflated (found 27 December 2026)

The v2.0 training set still contains altered copies (rotated, cropped, padded) of `plan-doc` test photos: 836 training
photos match 451 of the 746 PlantDoc tomato photos. The released v2.0 BioCLIP model scores 79.8% on the test photos
that have a copy in training and 50.5% on the others. Every `plan-doc` number in the v3 results, and the five-dataset
means that include it, should be read with that in mind. No copies of the Cameroon photos were found.

## v4: a new model for PlantDoc (training in progress)

`run_v4.py` trains three larger pretrained models (BioCLIP 2 ViT-L/14, DINOv2 ViT-L/14, DINOv3 ViT-L/16) twice: on the
cleaned v2.0 photos (`old_data`), and on those plus new public photos (`all_data`). The first shows the effect of the
model, the second the effect of the data. PlantWild, Eng-2026 E2 and Taiwan are training data in `all_data`, so they are
no longer test sets there. `v4_data.json` lists the removed copies, the 282 web photos used to choose the epoch and the
ensemble, and the new training photos. `plan-doc` and Cameroon are scored once, at the end.

A third variant, `restructured`, also sorts the v2.0 photos. 1,325 wilted plants labelled `bacterial_spot` are removed,
3,533 real field photos are moved out of the lab pool and shown more often (at most three versions of each photo), and
1,526 greenhouse photos of an unnamed virus, labelled `mosaic_virus` before, count half as mosaic and half as leaf curl.
The field photos were found with a classifier on image features and checked by eye on samples, not one by one.

A fourth variant, `team`, is `restructured` built from the team's full-size "master" dataset: 3,530 old field photos are
replaced by their full-size originals (up to 640 px instead of 256 px copies) and 693 field photos that were not in v2.0 are
added. Of the 4,820 extra leaf photos in "master", 792 were dropped as copies of test or validation photos; most of the
rest are laboratory photos or versions of photos already in the set. The photos are private, so only file names are listed
here, and the kernel reads them from the output of a private Kaggle kernel.

    python make_v4_kernel.py all_data OUT_DIR   # writes a one-file Kaggle kernel

## Result of v4 so far (28 Dec 2026)

Three-model ensembles (BioCLIP 2-L + DINOv2-L + DINOv3-L). The variant and the ensemble were chosen on the 282 web photos.

| Model | Web validation | plan-doc (743) | plan-doc, 283 photos without a copy in the v2.0 training set | Cameroon crops |
|---|---|---|---|---|
| v2.0 DINOv2 + BioCLIP | 50.0 | inflated by copies | 53.4 | 58.35 |
| v4 `old_data` (DINOv2-L + DINOv3-L chosen) | 52.48 | 56.39 | 48.4 | **73.85** |
| v4 `all_data` | 71.28 | 67.16 | 63.6 | 56.17 |
| **v4 `restructured` (chosen)** | **74.11** | **66.22** | **62.9** | **63.44** |

The gain over v2.0 on the 283 photos is 9.5 points (95% interval 3.2 to 16.3). The weakest class on plan-doc is
septoria spot (42% right), mostly read as bacterial spot or early blight. The `team`
variant (DINOv2-L only) reached 68.44 on web validation against 72.34 for `restructured`, so it is not used.

**Model or data?** With the cleaned old photos only, the larger models do not beat v2.0 on the 283 photos (48.4 against
53.4, 95% interval of the difference -9.9 to -0.4; v2.0 was trained with copies of other test photos, so this is not a
fully even comparison). Adding and restructuring the data gains 9.8 points on plan-doc (5.8 to 13.9) and 14.5 on the 283
photos (7.8 to 20.8). It costs about 10 points on Cameroon, where more healthy and leaf curl leaves are read as mosaic.

## Result of v3

All ensembles are DINOv2 + BioCLIP, 50/50. Accuracy is the mean over five test datasets (see the note on `plan-doc` above).

| | Mean | plan-doc | FieldPlant (Cameroon) | PlantWild | Eng-2026 E2 (South Asia) | Taiwan |
|---|---:|---:|---:|---:|---:|---:|
| v2.0 ensemble | 69.80% | 67.83% | 58.35% | 54.60% | 72.05% | 96.18% |
| **v3 ensemble** | **70.69%** | 67.56% | 63.20% | 54.70% | 71.15% | 96.82% |

Both rows use the fixed crop (see below). v2.0 with its original crop scored 69.56% in the same run, matching the published 69.55%.

- The gain is **0.88 points** (95% interval 0.05 to 1.72), before rounding of the two means.
- Nearly all of it comes from Cameroon (+4.85). `plan-doc` (-0.27) and South Asia (-0.90) went down slightly.
- **Weight averaging did not help.** On the validation images, averaging never matched the best single run, so v3
  uses one new run per backbone: seed 1 for BioCLIP and seed 2 for DINOv2. The gain therefore comes from picking the
  best of three runs on validation, plus eight views per photo.
- The interval covers the choice of test photos, not the luck of a training run, so the real uncertainty is larger.

Full numbers are in [`v3_results.csv`](v3_results.csv) and [`v3_summary.json`](v3_summary.json).

## Baseline

| v2.0 model | Mean over five unseen datasets |
|---|---:|
| DINOv2-B/14 | 63.84% |
| BioCLIP ViT-B/16 | 68.32% |
| DINOv2 + BioCLIP, 50/50 | **69.55%** |

### v2.0 re-scored on a CPU, before the new training

| DINOv2 + BioCLIP | Mean over five unseen datasets |
|---|---:|
| Original crop, one view (our rerun of the published 69.55%) | 69.45% |
| Fixed crop, one view | 69.69% |
| Fixed crop, eight views | 69.94% |

Eight views add 0.25 points (95% interval -0.24 to +0.76), so that gain is not statistically clear.
These runs used the released checkpoints on a CPU. The `plan-doc` column uses the eight-view predictions saved
in the original repository in every row. All numbers are in [`rescored_v2.csv`](rescored_v2.csv).

## What changes

1. **More runs, same model size.** Each backbone is trained twice more. Only the data order and augmentation
   seed differ. The weights of the runs are averaged into one model where that helps on validation (it did not).
2. **Eight views on every test set.** v2.0 averaged eight views on `plan-doc` and used one view elsewhere.
3. **A fixed crop.** The v2.0 BioCLIP and M4 scripts compute the bottom edge of each FieldPlant (Cameroon) leaf
   crop from the box width instead of its height. The M1, M2 and M3 training scripts have the correct formula.

## Keeping the comparison fair

- The main comparison is fixed before training: v3 ensemble against v2.0 ensemble, 50/50 weights, both with the
  fixed crop. The gain is reported with a 95% interval.
- The five unseen datasets are never used to choose anything during training or averaging. A run joins the average
  only if accuracy on the training-domain validation images does not drop.
- The idea of using eight views everywhere was partly informed by v2.0 results already published on `plan-doc` and
  FieldPlant. The results table therefore also shows v3 with the v2.0 views.
- The effect of the crop fix is shown on its own row and is not counted as a model improvement.

## Run it

It needs a Kaggle account with GPU access and internet turned on for the notebook.

1. Put your own Kaggle username in the `id` in `kernel-metadata.json`.
2. Run `kaggle kernels push -p . --accelerator NvidiaTeslaT4`.

One v2.0 training run took about 50 to 65 minutes on two T4 GPUs, and this trains four.
Results are written to `v3_results.csv` and `v3_summary.json`, and the models to `v3_dinov2.pth` and `v3_bioclip.pth`.

## Tests

```
git clone https://github.com/Ziad-irl/tomato-leaf-disease-classification /tmp/base_v2
pytest
```

## v5: trained on Tomato Leaf Master v3

`run_v5.py` trains on the team's Tomato Leaf Master v3 dataset (21 classes, version 1). Recipe tests on the validation
photos led to: 320 px, no photos of other crops, and two sources with doubtful labels ("vidyawaykule real images" and
"smartagrotech") left out. DINOv3-L + BioCLIP 2-L was chosen on the validation photos, then scored once.

| Model | Validation web (278) | Validation field (368) | PlantDoc (743) | Cameroon leaves (413) |
|---|---|---|---|---|
| **v5 DINOv3-L + BioCLIP 2-L (chosen)** | 75.18 | 88.59 | **65.95** | **41.40** |
| v5 DINOv3-L | 72.66 | 86.68 | 67.03 | 50.12 |
| v5 DINOv2-L | 70.14 | 85.33 | 66.22 | 60.05 |
| v5 BioCLIP 2-L | 73.74 | 86.96 | 64.74 | 35.59 |
| v5 DINOv3-B | 68.71 | 82.88 | 66.22 | 46.73 |
| v4 restructured (three models) | | | 66.22 | 63.44 |

v5 did not improve on v4: PlantDoc is the same (difference -0.1 points, 95% interval -3.0 to 2.7) and Cameroon is much
lower. Healthy Cameroon leaves are often read as early blight or mosaic virus, and curled leaves as other diseases.

`v5_plan_plantdoc.json` measures what PlantDoc's own photos add (five parts cut by scene). Its numbers answer a
different question and must not be mixed with the table above.
