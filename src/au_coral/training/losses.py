"""CORAL objective and whole-vector shuffle control."""
import torch


def covariance(z):
    if z.ndim != 2 or len(z) < 2:
        raise ValueError("Covariance requires [B, d], B > 1")
    centered = z.float() - z.float().mean(0, keepdim=True)
    return centered.T @ centered / (len(z) - 1)


def coral(source, target):
    if source.shape[-1] != target.shape[-1]:
        raise ValueError("Feature dimensions differ")
    return (covariance(source) - covariance(target)).square().mean() / 4


def shuffle_vectors(scores, valid, generator):
    result = scores.clone()
    changed = eligible = 0
    for mask in torch.unique(valid, dim=0):
        indices = torch.where((valid == mask).all(1))[0]
        if not mask.any() or len(indices) < 2:
            continue
        permutation = torch.randperm(len(indices), generator=generator).to(indices.device)
        result[indices] = scores[indices[permutation]]
        changed += int((result[indices] != scores[indices]).any(1).sum())
        eligible += len(indices)
    return result, changed, eligible
