"""Pack complete images into batches with a soft person-count budget."""

import torch
from torch.utils.data import Sampler


class WholeImageBatchSampler(Sampler):
    def __init__(self, image_ids, batch_size, shuffle=False):
        ids = torch.as_tensor(image_ids).reshape(-1)
        self.groups = [torch.where(ids == uid)[0].tolist() for uid in torch.unique(ids)]
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.generator = torch.Generator().manual_seed(torch.initial_seed())
        if batch_size < 1 or len(ids) == 0:
            raise ValueError("Whole-image batches require a positive budget and nonempty data")
        if shuffle and len(ids) < 2:
            raise ValueError("Shuffled whole-image training requires at least two instances for BatchNorm")

    def __iter__(self):
        order = torch.randperm(len(self.groups), generator=self.generator).tolist() if self.shuffle else range(len(self.groups))
        batches = self._pack(order)
        self._length = len(batches)
        return iter(batches)

    def _pack(self, order):
        batches = []
        batch = []
        for i in order:
            group = self.groups[i]
            if len(batch) >= 2 and len(batch) + len(group) > self.batch_size:
                batches.append(batch)
                batch = []
            batch.extend(group)
        if batch:
            if len(batch) == 1 and batches:
                batches[-1].extend(batch)
            else:
                batches.append(batch)
        return batches

    def __len__(self):
        return getattr(self, "_length", len(self._pack(range(len(self.groups)))))
