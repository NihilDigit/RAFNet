# Earlier v1 experiments

This page documents the published v1 snapshot, not the revised-paper results.
The original files remain available at the [v1 tag](https://github.com/NihilDigit/RAFNet/tree/v1).

From a v1 checkout on Linux, the existing Pixi tasks provide its training and
demo workflow:

```bash
pixi install
pixi run smoke
pixi run repro-main
pixi run repro
pixi run demo
```

The [v1 release](https://github.com/NihilDigit/RAFNet/releases/tag/v1) contains:

| Asset | SHA-256 |
|---|---|
| `rafnet_features.tar.gz` | `46f6f8b082bde00996ceae8461a48b5e84b5619df54e365a1db005ba2612bbb9` |
| `rafnet_checkpoints.tar.gz` | `35b4746a6397a8fe8155197f39de677d88392839ffffda96c348022c3e95348d` |

The demo uses cached features from original images and face-blurred display
images. Re-extracting features from the blurred images is a different input
condition. The old demo numbers and old no-Null metric do not describe the
revised-paper evaluation protocol.

For new-image feature extraction, follow the upstream GroupRec setup and obtain
its pretrained weights and SMPL assets under their respective licenses. See the
v1 README for the original paths and commands.
