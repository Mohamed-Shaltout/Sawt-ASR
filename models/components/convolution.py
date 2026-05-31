"""Convolutional blocks for ASR feature encoding and context mapping."""

import torch
import torch.nn as nn

class CNNStem(nn.Module):
    """Whisper's CNN Stem (2 x 1D-Conv downsampling by 2 each, 4x total)."""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=2, padding=1)
        self.gelu1 = nn.GELU()
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=2, padding=1)
        self.gelu2 = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, n_mels, T]
        x = self.conv1(x)
        x = self.gelu1(x)
        x = self.conv2(x)
        x = self.gelu2(x)
        # returns [B, out_channels, T // 4]
        return x

class TemporalConvEncoder(nn.Module):
    """TCN feature encoder for XLS-R (Wav2Vec2)."""
    def __init__(self, in_channels: int, channels: list, kernel_sizes: list, strides: list):
        super().__init__()
        layers = []
        current_in = in_channels
        for c, k, s in zip(channels, kernel_sizes, strides):
            layers.append(nn.Conv1d(current_in, c, kernel_size=k, stride=s, bias=False))
            groups = max(1, c // 16) # Simple heuristic for group norm
            layers.append(nn.GroupNorm(groups, c))
            layers.append(nn.GELU())
            current_in = c
        self.encoder = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T] or [B, 1, T]
        if x.dim() == 2:
            x = x.unsqueeze(1)
        return self.encoder(x)

class ConformerConvModule(nn.Module):
    """Convolution module for Conformer."""
    def __init__(self, d_model: int, kernel_size: int = 31, dropout: float = 0.1):
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model)
        self.pointwise_conv1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1, bias=True)
        self.glu = nn.GLU(dim=1)
        
        # Depthwise conv
        self.depthwise_conv = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size, 
            stride=1, padding=kernel_size // 2, groups=d_model, bias=True
        )
        self.batch_norm = nn.BatchNorm1d(d_model)
        self.activation = nn.SiLU()
        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, kernel_size=1, bias=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm
        x = self.layer_norm(x)
        # Transpose to [B, C, T]
        x = x.transpose(1, 2)
        x = self.pointwise_conv1(x)
        x = self.glu(x)
        x = self.depthwise_conv(x)
        x = self.batch_norm(x)
        x = self.activation(x)
        x = self.pointwise_conv2(x)
        x = self.dropout(x)
        # Transpose back
        return x.transpose(1, 2)

class ConvSubsampling(nn.Module):
    """2D Convolution Subsampling for Conformer (4x temporal downsampling)."""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        # 4x temporal downsampling: 2x2D-Conv with stride=2
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, stride=2, padding=1)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=3, stride=2, padding=1)
        self.relu2 = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, F, T] (where F is n_mels)
        x = x.unsqueeze(1) # [B, 1, F, T]
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.conv2(x)
        x = self.relu2(x)
        
        b, c, f, t = x.size()
        # Flatten channels and frequency (features)
        x = x.view(b, c * f, t)
        return x
