"""Source Swin model and prototype classifier."""
import torch
from torch import nn

class SourcePrototypeClassifier(nn.Module):
    def __init__(self, backbone, feature_dim, num_classes=7):
        super().__init__()
        if feature_dim <= 0 or num_classes <= 0:
            raise ValueError("Feature and class dimensions must be positive")
        self.backbone = backbone
        self.feature_dim = feature_dim
        self.source_prototypes = nn.Parameter(torch.empty(num_classes, feature_dim))
        nn.init.trunc_normal_(self.source_prototypes, std=.02)

    def forward(self, images):
        features = self.backbone(images)
        if features.ndim != 2 or features.shape[1] != self.feature_dim:
            raise ValueError("Unexpected source feature shape")
        return features, features @ self.source_prototypes.T


def build_swin_t(weights=None):
    from torchvision.models import Swin_T_Weights, swin_t

    if weights not in {None, "IMAGENET1K_V1"}:
        raise ValueError("Unsupported Swin weights")
    backbone = swin_t(weights=Swin_T_Weights.IMAGENET1K_V1 if weights else None)
    dimension = backbone.head.in_features
    backbone.head = nn.Identity()
    return SourcePrototypeClassifier(backbone, dimension)
