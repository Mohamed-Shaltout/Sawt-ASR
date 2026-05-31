"""Positional encodings for Transformers and Conformers."""

import torch
import torch.nn as nn
import math

class SinusoidalPositionalEncoding(nn.Module):
    """Standard absolute sinusoidal positional encoding."""
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape [batch_size, seq_len, d_model]
        """
        seq_len = x.size(1)
        return x + self.pe[:seq_len, :].unsqueeze(0)


class RelativePositionalEncoding(nn.Module):
    """Relative sinusoidal positional encoding used in Conformer."""
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.pe = self._build_relative_pe(max_len, d_model)
        
    def _build_relative_pe(self, max_len: int, d_model: int) -> torch.Tensor:
        pe = torch.zeros(max_len * 2 - 1, d_model)
        position = torch.arange(-(max_len - 1), max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe

    def forward(self, seq_len: int) -> torch.Tensor:
        """
        Args:
            seq_len: Current sequence length.
        Returns:
            pe: Tensor of shape [2 * seq_len - 1, d_model]
        """
        start = self.max_len - seq_len
        end = self.max_len + seq_len - 1
        return self.pe[start:end, :].to(device=self.pe.device)


class ConvPositionalEncoding(nn.Module):
    """Convolutional positional encoding for XLS-R (Wav2Vec2) context network."""
    def __init__(self, d_model: int, kernel_size: int = 128, groups: int = 16):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=groups
        )
        self.conv = nn.utils.weight_norm(self.conv, name='weight', dim=2)
        self.gelu = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape [batch_size, seq_len, d_model]
        """
        # Conv1d expects [batch_size, channels, seq_len]
        x_conv = x.transpose(1, 2)
        x_conv = self.conv(x_conv)
        # Handle padding offset if kernel size is even/odd
        if x_conv.size(2) > x.size(1):
            x_conv = x_conv[:, :, :x.size(1)]
        x_conv = self.gelu(x_conv)
        return x + x_conv.transpose(1, 2)
