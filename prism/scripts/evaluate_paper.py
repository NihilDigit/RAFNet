"""Evaluate saved paper checkpoints on cached features and export predictions."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from prism.data.datasets import MultiModalDataset  # noqa: E402
from prism.data.image_batches import WholeImageBatchSampler  # noqa: E402
from prism.models import MODELS  # noqa: E402
from prism.utils import load_config  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='rafnet', help='Name under prism/configs/paper/')
    parser.add_argument('--seeds', default='41,42,43,44,45')
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output', type=Path, default=Path('results/paper_predictions'))
    args = parser.parse_args()
    torch.set_num_threads(4)
    cfg = load_config(f'prism/configs/paper/{args.model}.yaml')
    ds = MultiModalDataset(cfg['datasets']['test']['params']['features_path'],
                          cfg['model']['params']['modalities'])
    features = torch.cat([ds.features[m] for m in ds.modalities], dim=1)
    if cfg['training'].get('whole_images', False):
        batches = list(WholeImageBatchSampler(ds.image_ids, cfg['training']['batch_size']))
    else:
        batches = [list(range(i, min(i + 128, len(ds)))) for i in range(0, len(ds), 128)]
    args.output.mkdir(parents=True, exist_ok=True)
    for seed in map(int, args.seeds.split(',')):
        checkpoint = Path(cfg['training']['output_dir']) / f'seed_{seed}/best_model.pth'
        model = MODELS.build(cfg['model']['name'], **cfg['model']['params'])
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        model.eval().to(args.device)
        logits = np.empty((len(ds), cfg['model']['params']['num_classes']), dtype=np.float32)
        with torch.inference_mode():
            for batch in batches:
                output = model(features[batch].to(args.device))
                if isinstance(output, tuple):
                    output = output[0]
                logits[batch] = output.cpu().numpy()
        name = 'spatial' if args.model == 'rafnet' else args.model
        path = args.output / f'{name}_seed{seed}.npz'
        np.savez_compressed(path, labels=ds.labels.numpy(), logits=logits)
        print(f'{args.model} seed {seed}: saved {len(ds)} predictions to {path}', flush=True)


if __name__ == '__main__':
    main()
