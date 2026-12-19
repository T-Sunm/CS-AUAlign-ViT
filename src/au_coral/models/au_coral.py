"""Within-image AU attention and residual fusion."""
import torch
from torch import nn


class AUCoral(nn.Module):
    def __init__(self, source, pooling="attention", hidden_dim=128):
        super().__init__()
        if pooling not in {"none", "attention", "uniform", "direct"}:
            raise ValueError("Unknown pooling mode")
        self.source, self.pooling = source, pooling
        if pooling in {"attention", "uniform"}:
            self.queries = nn.Parameter(torch.randn(12, hidden_dim) * 0.02)
            self.query = nn.Linear(hidden_dim, hidden_dim)
            self.key = nn.Linear(source.feature_dim, hidden_dim)
            self.value = nn.Linear(source.feature_dim, hidden_dim)
        if pooling != "none":
            self.output = nn.Linear(12 if pooling == "direct" else hidden_dim,
                                    source.feature_dim, bias=False)
            nn.init.zeros_(self.output.weight)

    def forward(self, images, scores=None, valid=None):
        backbone = self.source.backbone
        spatial = backbone.norm(backbone.features(images))
        g = backbone.head(backbone.flatten(backbone.avgpool(backbone.permute(spatial))))
        z, attention = g, None
        if self.pooling != "none":
            if scores is None or valid is None or scores.shape != (len(images), 12):
                raise ValueError("Expected AU scores and validity [B, 12]")
            if valid.shape != scores.shape:
                raise ValueError("AU validity shape differs")
            p = scores.float().masked_fill(~valid.bool(), 0)
            if not torch.isfinite(p).all() or (p < 0).any():
                raise ValueError("AU scores must be finite and nonnegative")
            if self.pooling == "direct":
                u = p
            else:
                tokens = spatial.flatten(1, 2)
                q = self.query(self.queries)
                attention = (q @ self.key(tokens).transpose(-1, -2) / q.shape[-1] ** .5).softmax(-1)
                regions = attention @ self.value(tokens)
                weights = valid.float() if self.pooling == "uniform" else p
                u = (regions.float() * weights[..., None]).sum(1)
                u = u / (weights.sum(1, keepdim=True) + 1e-6)
            z = g + self.output(u)
        return {"g": g, "z": z, "logits": z @ self.source.source_prototypes.T,
                "attention": attention}
