"""Reconstruct the held-out source validation split."""
import random
from collections import defaultdict

def stratified_split_indices(samples, validation_ratio, seed):
    """Reproduce the source checkpoint's ID-sorted, per-class seeded split."""
    if not 0 < validation_ratio < 1:
        raise ValueError("Validation ratio must lie between zero and one")
    groups = defaultdict(list)
    for index, sample in enumerate(samples):
        groups[sample["label"]].append((sample["sample_id"], index))
    training, validation = [], []
    for label, members in sorted(groups.items()):
        if len(members) < 2:
            raise ValueError(f"Class {label} needs at least two samples")
        members.sort()
        random.Random(f"{seed}:{label}").shuffle(members)
        count = min(len(members) - 1, max(1, int(len(members) * validation_ratio + .5)))
        validation.extend(index for _, index in members[:count])
        training.extend(index for _, index in members[count:])
    return sorted(training), sorted(validation)
