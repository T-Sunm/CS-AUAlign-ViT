"""Source class-AU reference bank and target instance alignment."""

import time

import torch

from .au_alignment import region_features_and_weights


def _regions(tokens, au, tau_mask, epsilon):
    return region_features_and_weights(
        tokens, au["au"], au["mask"], au["au_valid"],
        au.get("spatial_valid", au["landmark_valid"]), tau_mask, epsilon,
    )


@torch.no_grad()
def refresh_source_au_prototypes(model, loader, device, *, num_classes, tau_mask,
                                 n_eff_min, epsilon, epsilon_weight, epoch, step):
    if n_eff_min <= 0:
        raise ValueError("prototype_n_eff_min must be positive")
    sums = torch.zeros(num_classes, 12, 768, device=device)
    square_sums = torch.zeros(num_classes, 12, device=device)
    weight_sums = torch.zeros_like(square_sums)
    counts = torch.zeros(num_classes, device=device)
    seen = set()
    started = time.perf_counter()
    was_training = model.training
    try:
        model.eval()
        for images, labels, au, sample_ids in loader:
            if any(sample_id in seen for sample_id in sample_ids):
                raise ValueError("Source prototype loader repeated a sample")
            seen.update(sample_ids)
            labels = labels.to(device=device, dtype=torch.long)
            if ((labels < 0) | (labels >= num_classes)).any():
                raise ValueError("Source prototype labels are out of range")
            tokens = model.forward_source_native_tokens(images.to(device))
            regions, weights = _regions(tokens, au, tau_mask, epsilon)
            sums.index_add_(0, labels, regions * weights[..., None])
            weight_sums.index_add_(0, labels, weights)
            square_sums.index_add_(0, labels, weights.square())
            counts.index_add_(0, labels, torch.ones_like(labels, dtype=torch.float32))
    finally:
        model.train(was_training)
    if len(seen) != len(loader.dataset):
        raise ValueError("Source prototype loader did not visit every sample")
    n_eff = weight_sums.square() / (square_sums + epsilon)
    valid = (n_eff >= n_eff_min) & (weight_sums > epsilon_weight)
    return {
        "prototypes": (sums / (weight_sums[..., None] + epsilon)).cpu(),
        "valid": valid.cpu(),
        "n_eff": n_eff.cpu(),
        "weight_sums": weight_sums.cpu(),
        "mean_weights": (weight_sums / counts.clamp_min(1)[:, None]).cpu(),
        "sample_count": len(seen),
        "refresh_seconds": time.perf_counter() - started,
        "epoch": epoch,
        "step": step,
    }


def compute_class_au_loss(tokens, au, pseudo_labels, trusted_mask, bank, *,
                          tau_mask, q_c, epsilon):
    with torch.autocast(device_type=tokens.device.type, enabled=False):
        regions, weights = _regions(tokens.float(), au, tau_mask, epsilon)
        labels = pseudo_labels.to(device=tokens.device, dtype=torch.long)
        trusted = trusted_mask.to(device=tokens.device, dtype=torch.bool)
        classes = bank["prototypes"].shape[0]
        if ((labels[trusted] < 0) | (labels[trusted] >= classes)).any():
            raise ValueError("Trusted pseudo-label is out of range")
        safe_labels = labels.clone()
        safe_labels[~trusted] = 0
        prototypes = bank["prototypes"].to(tokens.device)[safe_labels].detach()
        valid = bank["valid"].to(tokens.device)[safe_labels]
        q = torch.as_tensor(q_c, device=tokens.device, dtype=torch.float32)
        omega = weights * q[None] * trusted[:, None] * valid
        distances = (regions - prototypes).square().sum(dim=-1)
        numerator = omega * distances
        loss = numerator.sum() / (omega.sum() + epsilon)
        by_class = torch.zeros(classes, device=tokens.device).index_add_(0, safe_labels, numerator.detach().sum(1))
    return loss, {
        "weight_sum": float(omega.sum().detach()),
        "pair_count": int((omega > 0).sum()),
        "sample_coverage": float((omega > 0).any(1).float().mean()),
        "class_numerators": by_class.cpu().tolist(),
        "class_contribution": (by_class / (by_class.sum() + epsilon)).cpu().tolist(),
        "class_loss": (by_class / (omega.sum().detach() + epsilon)).cpu().tolist(),
    }
