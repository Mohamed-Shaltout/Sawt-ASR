"""Feed-Forward Networks for ASR Models."""

import torch
import torch.nn as nn

class FeedForwardModule(nn.Module):
    """Standard Transformer Feed-Forward Network."""
    def __init__(self, d_model: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, ffn_dim)
        self.activation = nn.SiLU() # Swish activation used in many modern architectures
        self.dropout1 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(ffn_dim, d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout1(x)
        x = self.linear2(x)
        x = self.dropout2(x)
        return x

class MacaronFeedForward(nn.Module):
    """Macaron-style half-step FFN for Conformer."""
    def __init__(self, d_model: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        self.ffn = FeedForwardModule(d_model, ffn_dim, dropout)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm
        x_norm = self.layer_norm(x)
        # Returns 0.5 * FFN(LayerNorm(x)) for the residual connection
        return 0.5 * self.ffn(x_norm)
