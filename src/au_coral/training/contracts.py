"""Checks shared by matched ablation runs."""


def validate_reference(reference, current):
    for key in ("config", "classes", "seed", "preprocessing", "data_policy",
                "source_validation", "split_sha256"):
        if reference.get(key) != current[key]:
            raise ValueError(f"Reference run differs: {key}")
    for key in ("source_checkpoint", "source_manifest", "target_manifest"):
        if reference["inputs"].get(key) != current["inputs"][key]:
            raise ValueError(f"Reference input differs: {key}")
    for key in current["inputs"].keys() & reference["inputs"].keys():
        if current["inputs"][key] != reference["inputs"][key]:
            raise ValueError(f"Reference input differs: {key}")
    if reference["architecture"]["freeze_head"] != current["architecture"]["freeze_head"]:
        raise ValueError("Reference run has a different frozen-head policy")
