"""Image preprocessing and deterministic worker seeds."""
import random

import numpy as np
import torch

def build_transform(training, image_size=224, mean=(.485, .456, .406), std=(.229, .224, .225)):
    from torchvision import transforms as T
    from torchvision.transforms import InterpolationMode

    if image_size <= 0 or len(mean) != 3 or len(std) != 3 or any(x <= 0 for x in std):
        raise ValueError("Invalid image preprocessing")
    operations = [T.Resize((image_size, image_size), interpolation=InterpolationMode.BILINEAR)]
    if training:
        operations.append(T.RandomHorizontalFlip(.5))
    return T.Compose([*operations, T.ToTensor(), T.Normalize(mean, std)])


def _seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)
