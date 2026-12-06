# Paper experiments

Run commands from the repository root. The NCST protocol uses four target
behaviors plus the auxiliary Null label. Training uses five outputs, and model
selection uses validation F4 with the fixed target set `[0, 1, 2, 4]`.

## Train the main configurations

The paper configurations are in `prism/configs/paper/`:

| Configuration | Model | Batching |
|---|---|---|
| `convnext.yaml` | ConvNeXt-only | Shuffled instances |
| `gated.yaml` | GroupRec + ConvNeXt, Gated | Shuffled instances |
| `rafnet.yaml` | Gated + within-image Spatial | Complete images |

Place the corresponding feature files under `output/paper_features/`, named
`train_features_with_context.pkl`, `val_features_with_context.pkl`, and
`test_features_with_context.pkl`. Spatial requires the image identities and
normalized box geometry in these files. Paths can be changed in the YAML files.

```bash
python prism/scripts/train.py --model paper/convnext --seeds 41,42,43,44,45 --gpu 0
python prism/scripts/train.py --model paper/gated --seeds 41,42,43,44,45 --gpu 0
python prism/scripts/train.py --model paper/rafnet --seeds 41,42,43,44,45 --gpu 0
```

These use the existing training driver, 100 epochs, AdamW, and validation-based
checkpoint selection. Outputs go to `results/paper/<model>/seed_<seed>/`.
Cross-backbone frozen ViT-B/16 ablations (`grouprec_vit_gated`,
`grouprec_vit_gated_whole`, `grouprec_vit_rafnet`) use the same driver and cached
feature files under `prism/configs/paper/`.
The experiments used Python 3.12 and PyTorch 2.8 with CUDA 12.8.
The original `pixi.toml` describes the Linux v1 environment; it is not a lockfile
for this newer experiment environment.

## Summarize predictions

The ordinary result-summary script reads NPZ files containing `labels` and
five-column `logits`. Files are named `<model>_seed<N>.npz`, for example
`gated_seed43.npz`. The complete model uses `spatial_seed<N>.npz` in the saved
experiment outputs. Put these in `results/paper_predictions/`, or provide a path:

```bash
python prism/scripts/summarize_paper.py --predictions results/paper_predictions
```

The script needs NumPy and writes `main.csv` and `per_class.csv` under
`results/paper_tables/`. It summarizes the runs present and includes the seed
count in `main.csv`. A single run has an empty SD field. For the main table,
all eight configurations use seeds 41–45.

| Metric | Instances | Classes averaged |
|---|---|---|
| F4 | True non-Null instances | Four fixed targets |
| F4_all | All instances | Four fixed targets |
| F5 | All instances | All five classes |

A target instance predicted as Null remains an error in F4. All class-wise F1
values use the full test cohort. Across-seed SD uses `ddof=0`.

## Download v2 assets

Download the assets from [v2](https://github.com/NihilDigit/RAFNet/releases/tag/v2)
and extract them from the repository root. For example:

```bash
gh release download v2 --repo NihilDigit/RAFNet --pattern 'rafnet_v2_*.tar.gz' --pattern 'SHA256SUMS.txt'
tar -xzf rafnet_v2_features.tar.gz
tar -xzf rafnet_v2_checkpoints.tar.gz
tar -xzf rafnet_v2_predictions.tar.gz
tar -xzf rafnet_v2_scb3u.tar.gz
```

| Asset | Contents |
|---|---|
| `rafnet_v2_features.tar.gz` | NCST train/validation/test features for six representations, labels, boxes and opaque image/group IDs; extracts to `output/paper_features/` |
| `rafnet_v2_checkpoints.tar.gz` | 100 checkpoints: 20 cached-feature configurations, seeds 41–45; extracts to `results/paper/` |
| `rafnet_v2_predictions.tar.gz` | NCST fixed predictions for trained runs plus five feature-perturbation conditions, including the fine-tuned ViT-B/16 comparison; extracts to `results/paper_predictions/` |
| `rafnet_v2_scb3u.tar.gz` | SCB3-U features, 15 ConvNeXt/Gated/RAFNet checkpoints and 16 prediction runs; extracts to `output/scb_features/` and `results/` |

Images, original file paths, classroom names, recording dates, and upstream
encoder weights are not included. Feature values, labels and instance order are
preserved. Opaque image IDs preserve image membership for spatial aggregation;
opaque group IDs preserve the grouped evaluation units. Prediction-only results
include the image-trained comparisons, but their image-training checkpoints and
private training images are not part of the cached-feature checkpoint archive.
The homogeneous-image restoration experiment is represented by saved predictions;
its expanded training features are not part of this download.

## Evaluate checkpoints

With Python 3.12, install the cached-feature dependencies (choose the matching
PyTorch CUDA build when using a GPU):

```bash
uv pip install -r requirements-v2.txt
python prism/scripts/evaluate_paper.py --model rafnet --device cuda:0
python prism/scripts/evaluate_paper.py --model gated --device cuda:0
python prism/scripts/evaluate_paper.py --model convnext --device cuda:0
python prism/scripts/summarize_paper.py
```

Use `--device cpu` for CPU inference. `--seeds 43` evaluates a single checkpoint.
The complete-model predictions use the name `spatial_seed<N>.npz` to match the
paper result records. For any released ablation, use its config filename stem as
`--model` and select its output with `summarize_paper.py --models <name>`.

For SCB3-U, label 3 is Bowing Head, not Null. Select the five-class protocol:

```bash
python prism/scripts/evaluate_paper.py --model scb_rafnet --output results/scb_recomputed
python prism/scripts/summarize_paper.py --dataset scb3u --predictions results/scb_recomputed --output results/scb_tables
```

Summarize the supplied SCB3-U comparison predictions by using
`--predictions results/scb_predictions` instead.

## Earlier results and upstream dependencies

The [v1 release](https://github.com/NihilDigit/RAFNet/releases/tag/v1) remains
available for the earlier protocol. Its checkpoints, metrics, and demo results
belong to that version. See [v1 reproduction](v1-reproduction.md).

Raw NCST images are not distributed. The supplied demo images are face-blurred,
while their cached features were extracted from the original images. Blurring
display images does not establish that learned features are anonymous.
GroupRec/SMPL weights retain their upstream access and license requirements.
