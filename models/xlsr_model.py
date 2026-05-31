"""XLS-R style (Wav2Vec2) architecture for ASR fine-tuning."""

import torch
import torch.nn as nn
from typing import Optional, Tuple

from config import XLSRConfig
from models.components.convolution import TemporalConvEncoder
from models.components.positional import ConvPositionalEncoding
from models.components.attention import MultiHeadSelfAttention
from models.components.feedforward import FeedForwardModule

class XLSRContextLayer(nn.Module):
    def __init__(self, config: XLSRConfig):
        super().__init__()
        self.self_attn = MultiHeadSelfAttention(config.d_model, config.encoder_heads, config.encoder_dropout)
        self.self_attn_layer_norm = nn.LayerNorm(config.d_model)
        
        self.ffn = FeedForwardModule(config.d_model, config.encoder_ffn_dim, config.encoder_dropout)
        self.ffn_layer_norm = nn.LayerNorm(config.d_model)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        residual = x
        x = self.self_attn_layer_norm(x)
        x = self.self_attn(x, mask=mask)
        x = x + residual

        residual = x
        x = self.ffn_layer_norm(x)
        x = self.ffn(x)
        x = x + residual
        return x

class XLSRModel(nn.Module):
    """
    XLS-R (Wav2Vec2) Architecture for ASR Fine-Tuning.
    
    This model implements the architecture of Wav2Vec2/XLS-R. It processes raw audio 
    waveforms directly using a multi-layer Temporal Convolutional Network (TCN) feature 
    encoder. The resulting representations are then passed into a deep Transformer Context Network.
    
    This architecture is particularly effective for cross-lingual speech representation 
    and is typically fine-tuned using Connectionist Temporal Classification (CTC) loss.
    
    Args:
        config (XLSRConfig): Configuration object containing hyperparameters such as 
                             `tcn_channels`, `encoder_layers`, `vocab_size`, etc.
    """
    def __init__(self, config: XLSRConfig):
        super().__init__()
        self.config = config
        
        self.feature_encoder = TemporalConvEncoder(
            in_channels=1,
            channels=config.tcn_channels,
            kernel_sizes=config.tcn_kernel_sizes,
            strides=config.tcn_strides
        )
        
        self.feature_proj = nn.Linear(config.tcn_channels[-1], config.d_model)
        self.pos_encoder = ConvPositionalEncoding(config.d_model, config.conv_pos_kernel, config.conv_pos_groups)
        self.dropout = nn.Dropout(config.encoder_dropout)

        self.context_layers = nn.ModuleList([XLSRContextLayer(config) for _ in range(config.encoder_layers)])
        self.layer_norm = nn.LayerNorm(config.d_model)
        
        self.ctc_head = nn.Linear(config.d_model, config.vocab_size)

    def get_feat_extract_output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        out_lengths = input_lengths.clone()
        for k, s in zip(self.config.tcn_kernel_sizes, self.config.tcn_strides):
            out_lengths = ((out_lengths - k) // s) + 1
        return torch.clamp(out_lengths, min=1)

    def forward(self, features: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        features: [B, T] or [B, 1, T] raw waveform
        """
        x = self.feature_encoder(features) # [B, C, T']
        x = x.transpose(1, 2) # [B, T', C]
        x = self.feature_proj(x)
        
        x = self.pos_encoder(x)
        x = self.dropout(x)
        
        mask = None
        out_lengths = None
        if lengths is not None:
            out_lengths = self.get_feat_extract_output_lengths(lengths)
            b, t, _ = x.size()
            mask = torch.arange(t, device=x.device).unsqueeze(0) < out_lengths.unsqueeze(1)
            mask = mask.unsqueeze(1).unsqueeze(2) # [B, 1, 1, T]
            
        for layer in self.context_layers:
            x = layer(x, mask=mask)
            
        x = self.layer_norm(x)
        logits = self.ctc_head(x) # [B, T', vocab_size]
        
        return logits, out_lengths
