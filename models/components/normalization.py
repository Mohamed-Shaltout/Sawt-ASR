"""Normalization layers for ASR models."""

import torch
import torch.nn as nn

class LayerNorm(nn.Module):
    """Standard LayerNorm with bias."""
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer_norm(x)

class ConditionalBatchNorm(nn.Module):
    """Batch normalization for 1D sequences."""
    def __init__(self, num_features: int, eps: float = 1e-5):
        super().__init__()
        self.batch_norm = nn.BatchNorm1d(num_features, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x is [B, T, C], BatchNorm1d needs [B, C, T]
        x = x.transpose(1, 2)
        x = self.batch_norm(x)
        return x.transpose(1, 2)
