from copy import deepcopy

import pytest

from au_coral.training.contracts import validate_reference


def contract():
    return {"config": {"batch_size": 64, "steps": 1000}, "classes": list(range(7)),
            "seed": 42, "preprocessing": {"image_size": 224}, "data_policy": "v1",
            "source_validation": {"seed": 42, "validation_ratio": .1}, "split_sha256": "split",
            "inputs": {"source_checkpoint": "checkpoint", "source_manifest": "source",
                       "target_manifest": "target"},
            "architecture": {"run": "A", "freeze_head": False}}


def test_architecture_can_change_but_shared_protocol_cannot():
    reference = contract()
    current = deepcopy(reference)
    current["architecture"]["run"] = "C"
    current["inputs"]["source_au_cache"] = "hybrid"
    validate_reference(reference, current)
    for key, value in (("config", {"batch_size": 32, "steps": 1000}),
                       ("split_sha256", "different"), ("data_policy", "different")):
        changed = deepcopy(current)
        changed[key] = value
        with pytest.raises(ValueError, match=key):
            validate_reference(reference, changed)
    current["inputs"]["source_checkpoint"] = "different"
    with pytest.raises(ValueError, match="source_checkpoint"):
        validate_reference(reference, current)


def test_au_runs_must_share_cache_identity():
    reference = contract()
    reference["inputs"]["source_au_cache"] = "one"
    current = deepcopy(reference)
    current["inputs"]["source_au_cache"] = "two"
    with pytest.raises(ValueError, match="source_au_cache"):
        validate_reference(reference, current)
