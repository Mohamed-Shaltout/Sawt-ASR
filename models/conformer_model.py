"""Conformer architecture (Gulati et al., 2020) for ASR."""

import torch
import torch.nn as nn
from typing import Optional, Tuple

from config import ConformerConfig
from models.components.convolution import ConvSubsampling, ConformerConvModule
from models.components.attention import RelativeMultiHeadAttention
from models.components.positional import RelativePositionalEncoding
from models.components.feedforward import MacaronFeedForward

class ConformerBlock(nn.Module):
    def __init__(self, config: ConformerConfig):
        super().__init__()
        self.ffn1 = MacaronFeedForward(config.d_model, config.ffn_dim, config.ffn_dropout)
        
        self.self_attn = RelativeMultiHeadAttention(config.d_model, config.num_heads, config.attn_dropout)
        self.self_attn_layer_norm = nn.LayerNorm(config.d_model)
        
        self.conv_module = ConformerConvModule(config.d_model, config.conv_kernel_size, config.conv_dropout)
        
        self.ffn2 = MacaronFeedForward(config.d_model, config.ffn_dim, config.ffn_dropout)
        
        self.layer_norm = nn.LayerNorm(config.d_model)

    def forward(self, x: torch.Tensor, pos_emb: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # 1. Macaron FFN (Half-step)
        x = x + self.ffn1(x)
        
        # 2. Multi-Head Self Attention
        residual = x
        x = self.self_attn_layer_norm(x)
        x = self.self_attn(x, pos_emb, mask=mask)
        x = x + residual
        
        # 3. Convolution Module
        x = x + self.conv_module(x)
        
        # 4. Macaron FFN (Half-step)
        x = x + self.ffn2(x)
        
        # 5. Layer Norm
        x = self.layer_norm(x)
        return x


class ConformerModel(nn.Module):
    """
    Conformer Acoustic Model with CTC Head (Gulati et al., 2020).
    
    The Conformer architecture marries Convolutional Neural Networks (CNNs) and 
    Transformers to model both local and global dependencies in audio sequences 
    efficiently. It employs a ConvSubsampling layer to reduce the time resolution, 
    followed by a series of Conformer blocks.
    
    Each Conformer block contains:
        1. A Feed-Forward module (half-step)
        2. A Multi-Head Self-Attention module with Relative Positional Encoding
        3. A Convolution module
        4. A second Feed-Forward module (half-step)
        
    Args:
        config (ConformerConfig): Configuration specifying `subsample_channels`, 
                                  `num_blocks`, `d_model`, `conv_kernel_size`, etc.
    """
    def __init__(self, config: ConformerConfig):
        super().__init__()
        self.config = config
        
        self.subsampling = ConvSubsampling(in_channels=1, out_channels=config.subsample_channels)
        
        f_dim_1 = ((config.n_mels + 2 * 1 - 3) // 2) + 1
        f_dim_2 = ((f_dim_1 + 2 * 1 - 3) // 2) + 1
        f_dim = config.subsample_channels * f_dim_2
        
        self.linear_proj = nn.Linear(f_dim, config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        
        self.pos_encoder = RelativePositionalEncoding(config.d_model)
        self.blocks = nn.ModuleList([ConformerBlock(config) for _ in range(config.num_blocks)])
        self.ctc_head = nn.Linear(config.d_model, config.vocab_size)

    def get_subsample_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        lengths = input_lengths
        lengths = ((lengths + 2 * 1 - 3) // 2) + 1
        lengths = ((lengths + 2 * 1 - 3) // 2) + 1
        return torch.clamp(lengths, min=1)

    def forward(self, features: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        features: [B, n_mels, T] log-mel spectrogram
        """
        x = self.subsampling(features) # [B, F, T']
        x = x.transpose(1, 2) # [B, T', F]
        x = self.linear_proj(x)
        x = self.dropout(x)
        
        b, t, _ = x.size()
        pos_emb = self.pos_encoder(t) # [2t-1, d_model]
        
        mask = None
        out_lengths = None
        if lengths is not None:
            out_lengths = self.get_subsample_lengths(lengths)
            mask = torch.arange(t, device=x.device).unsqueeze(0) < out_lengths.unsqueeze(1)
            mask = mask.unsqueeze(1).unsqueeze(2) # [B, 1, 1, T]
            
        for block in self.blocks:
            x = block(x, pos_emb, mask=mask)
            
        logits = self.ctc_head(x) # [B, T', vocab_size]
        
        return logits, out_lengths
