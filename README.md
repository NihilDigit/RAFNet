# RAFNet

**Fusing pretrained person and appearance features for dense classroom behavior recognition.**

RAFNet combines frozen GroupRec person embeddings and ConvNeXt appearance features
through adaptive gated fusion. The complete model adds spatial aggregation over
students in the same image. The base variant without Spatial is called **Gated**.
The implementation lives in `prism/`, the project's earlier development name.

![RAFNet architecture](assets/pipeline_revision.png)

## Revised-paper results

NCST primary F4 is Macro F1 over the fixed four target behaviors after excluding
true Null instances. Predictions of Null on target instances still count as
errors. Values below are mean ± population SD over seeds 41–45, except the
single-seed EduYOLO adaptation.

| Model | Encoder training | NCST F4 (%) | NCST F5 (%) |
|---|---|---:|---:|
| ConvNeXt-only | Frozen | 60.16 ± 0.81 | 47.13 ± 0.66 |
| Gated | Frozen | 62.73 ± 0.96 | 49.19 ± 0.82 |
| RAFNet (Gated + Spatial) | Frozen | 63.35 ± 1.42 | 49.56 ± 1.11 |
| ViT-B/16 | Fine-tuned | 63.42 ± 0.87 | 50.76 ± 0.97 |
| EduYOLO adapted | Trained from scratch | 50.51 | 41.75 |

RAFNet minus ConvNeXt has a mean F4 difference of 3.19 percentage points and a
paired classroom–date bootstrap 95% interval of [−0.05, 7.27]. Spatial minus Gated
has a mean difference of 0.62 points and interval [−1.05, 2.47]. These intervals
include zero. ViT has a slightly higher F4 mean and higher F5; the configurations
have different encoder-training scopes.

Independent training on SCB3-U yields 98.04 ± 0.08 five-class Macro F1 for complete
RAFNet. This is evaluation on that dataset's own split, not zero-shot transfer
from NCST.

## Run the experiments

See [paper reproduction](docs/paper-reproduction.md) for the three main training
configurations, feature layout, and metric definitions. They use the existing
training driver:

```bash
python prism/scripts/train.py --model paper/rafnet --seeds 41,42,43,44,45 --gpu 0
python prism/scripts/evaluate_paper.py --model rafnet
python prism/scripts/summarize_paper.py --predictions results/paper_predictions
```

The evaluation command exports predictions from saved checkpoints; the summary
command writes the main and per-class tables from saved labels and logits.
Both use cached features or predictions, without raw images. The released
ablation configurations are also under `prism/configs/paper/`.

The revised experiments used Python 3.12 and PyTorch 2.8 with CUDA 12.8. The
repository's original Pixi environment and shell reproduction tasks describe
[v1](docs/v1-reproduction.md), which used an earlier protocol. Use the
[v2 release](https://github.com/NihilDigit/RAFNet/releases/tag/v2) for the revised
features, checkpoints, and predictions. Download commands and asset coverage are
listed in [paper reproduction](docs/paper-reproduction.md).

## Code and data

- `prism/models/`: fusion classifiers and within-image spatial aggregation.
- `prism/configs/paper/`: main configurations for the revised manuscript.
- `prism/scripts/train.py`: training and validation-based checkpoint selection.
- `prism/scripts/evaluate_paper.py`: checkpoint inference on cached features.
- `prism/scripts/summarize_paper.py`: main and class-wise F1 summaries.
- `demo/`: earlier face-blurred examples with cached features and checkpoints.
- `model/`, `yolox/`, and related directories: GroupRec feature-extraction stack.

Raw NCST imagery is not publicly distributed. Demo features were extracted from
original images, while demo images were blurred for display. Learned embeddings
should not be assumed to anonymize the source data. Third-party pretrained
weights and SMPL assets are subject to their respective licenses and access terms.

## License and acknowledgments

Code uses the [MIT license](LICENSE). Third-party data and weights retain their
own terms. This work builds on [GroupRec](https://github.com/boycehbz/GroupRec),
HRNet, ConvNeXt, and the upstream pose and detection tooling.
