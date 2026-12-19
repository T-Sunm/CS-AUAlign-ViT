"""Attach cached AU scores to image datasets."""
import torch
from torch.utils.data import Dataset


class CachedFaces(Dataset):
    """Add hybrid AU scores to existing image-only datasets, including evaluation."""

    def __init__(self, faces, cache=None):
        self.faces, self.cache = faces, cache

    def __len__(self):
        return len(self.faces)

    def __getitem__(self, index):
        image, identity = self.faces[index]
        sample_id = self.faces.samples[index]["sample_id"]
        p, valid = (self.cache.get(sample_id) if self.cache else
                    (torch.zeros(12), torch.zeros(12, dtype=torch.bool)))
        result = {"image": image, "id": sample_id, "p": p, "valid": valid}
        if self.faces.role not in {"target_adaptation", "target_features"}:
            result["label"] = identity
        return result
