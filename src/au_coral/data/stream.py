"""Replayable batches: cursor counts consumed batches, never prefetched batches."""
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class SeededSamples(Dataset):
    def __init__(self, dataset, seed):
        self.dataset, self.seed = dataset, seed

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, key):
        epoch, index = key
        seed = (self.seed + epoch * len(self) + index) % (2**32)
        python_state, numpy_state = random.getstate(), np.random.get_state()
        torch_state = torch.get_rng_state()
        try:
            random.seed(seed)
            np.random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            return self.dataset[index]
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.set_rng_state(torch_state)


class BatchStream:
    def __init__(self, dataset, batch_size, seed, num_workers, consumed=0):
        self.dataset = SeededSamples(dataset, seed)
        self.batch_size, self.seed, self.num_workers = batch_size, seed, num_workers
        self.batches = len(dataset) // batch_size
        if self.batches < 1 or consumed < 0:
            raise ValueError("Invalid stream size/cursor")
        self.consumed, self.iterator = consumed, None

    def __next__(self):
        epoch, offset = divmod(self.consumed, self.batches)
        if self.iterator is None:
            generator = torch.Generator().manual_seed(self.seed + epoch)
            order = torch.randperm(len(self.dataset), generator=generator).tolist()
            batches = [[(epoch, i) for i in order[b * self.batch_size:(b + 1) * self.batch_size]]
                       for b in range(offset, self.batches)]
            loader = DataLoader(self.dataset, batch_sampler=batches, num_workers=self.num_workers,
                                generator=torch.Generator().manual_seed(self.seed + epoch))
            self.iterator = iter(loader)
        batch = next(self.iterator)
        self.consumed += 1
        if self.consumed % self.batches == 0:
            self.iterator = None
        return batch

    def state_dict(self):
        return {"consumed": self.consumed, "size": len(self.dataset),
                "batch_size": self.batch_size, "seed": self.seed}

    def load_state_dict(self, state):
        expected = self.state_dict()
        if any(state[key] != expected[key] for key in ("size", "batch_size", "seed")):
            raise ValueError("Data stream contract changed")
        self.consumed, self.iterator = state["consumed"], None
