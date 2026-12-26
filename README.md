# Tomato Leaf v3

An attempt to raise the accuracy of the general tomato leaf disease model without changing its
training data, backbones, model size or training hyperparameters.

This is separate from the [original v2.0 repository](https://github.com/Ziad-irl/tomato-leaf-disease-classification),
which is only read (pinned to commit `e43132e`) and never changed.

**Status:** the code is ready. The new models have not been trained yet, so there is no v3 accuracy to report.

## Baseline

| v2.0 model | Mean over five unseen datasets |
|---|---:|
| DINOv2-B/14 | 63.84% |
| BioCLIP ViT-B/16 | 68.32% |
| DINOv2 + BioCLIP, 50/50 | **69.55%** |

### v2.0 re-scored, no new training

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
   seed differ. The weights of the runs are then averaged into one model.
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
