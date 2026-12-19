"""Read the source checkpoint format used for initialization."""
import torch

from ..data.manifests import CLASSES

def load_checkpoint(path, model):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("schema_version") != 1:
        raise ValueError("Unsupported source checkpoint schema")
    if state.get("class_mapping") != list(CLASSES):
        raise ValueError("Source checkpoint class mapping differs")
    if state.get("feature_dim") != model.feature_dim:
        raise ValueError("Source checkpoint feature dimension differs")
    if state["source_prototypes"].shape != model.source_prototypes.shape:
        raise ValueError("Source prototype shape differs")
    model.backbone.load_state_dict(state["backbone_state_dict"])
    with torch.no_grad():
        model.source_prototypes.copy_(state["source_prototypes"])
    return state
