"""Whisper-style sequence-to-sequence model architecture."""

import torch
import torch.nn as nn
from typing import Optional, Tuple

from config import WhisperConfig
from models.components.convolution import CNNStem
from models.components.positional import SinusoidalPositionalEncoding
from models.components.attention import MultiHeadSelfAttention, MultiHeadCrossAttention
from models.components.feedforward import FeedForwardModule

class WhisperEncoderLayer(nn.Module):
    def __init__(self, config: WhisperConfig):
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


class WhisperDecoderLayer(nn.Module):
    def __init__(self, config: WhisperConfig):
        super().__init__()
        self.self_attn = MultiHeadSelfAttention(config.d_model, config.decoder_heads, config.decoder_dropout)
        self.self_attn_layer_norm = nn.LayerNorm(config.d_model)
        
        self.cross_attn = MultiHeadCrossAttention(config.d_model, config.decoder_heads, config.decoder_dropout)
        self.cross_attn_layer_norm = nn.LayerNorm(config.d_model)
        
        self.ffn = FeedForwardModule(config.d_model, config.decoder_ffn_dim, config.decoder_dropout)
        self.ffn_layer_norm = nn.LayerNorm(config.d_model)

    def forward(self, x: torch.Tensor, encoder_out: torch.Tensor, 
                self_attn_mask: Optional[torch.Tensor] = None, 
                cross_attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        residual = x
        x = self.self_attn_layer_norm(x)
        x = self.self_attn(x, mask=self_attn_mask)
        x = x + residual

        residual = x
        x = self.cross_attn_layer_norm(x)
        x = self.cross_attn(q=x, k=encoder_out, v=encoder_out, mask=cross_attn_mask)
        x = x + residual

        residual = x
        x = self.ffn_layer_norm(x)
        x = self.ffn(x)
        x = x + residual
        return x


class WhisperModel(nn.Module):
    """
    Whisper-style Transformer Encoder-Decoder Architecture for Speech Recognition.
    
    This model employs a standard sequence-to-sequence Transformer architecture, adapted
    for audio processing. It takes raw audio features (e.g., log-mel spectrograms), 
    processes them through a Convolutional Neural Network (CNN) stem to downsample the 
    temporal dimension, and then passes them through a Transformer Encoder.
    
    The Decoder auto-regressively predicts the transcript using cross-attention over 
    the encoder's output.
    
    Args:
        config (WhisperConfig): Configuration object containing hyperparameters such as 
                                `d_model`, `encoder_layers`, `decoder_layers`, etc.
    """
    def __init__(self, config: WhisperConfig):
        super().__init__()
        self.config = config
        
        self.cnn_stem = CNNStem(config.n_mels, config.cnn_channels)
        self.stem_proj = nn.Linear(config.cnn_channels, config.d_model) if config.cnn_channels != config.d_model else nn.Identity()
        
        self.encoder_pe = SinusoidalPositionalEncoding(config.d_model)
        self.encoder_layers = nn.ModuleList([WhisperEncoderLayer(config) for _ in range(config.encoder_layers)])
        self.encoder_ln = nn.LayerNorm(config.d_model)

        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.decoder_pe = SinusoidalPositionalEncoding(config.d_model, max_len=config.max_target_length)
        self.decoder_layers = nn.ModuleList([WhisperDecoderLayer(config) for _ in range(config.decoder_layers)])
        self.decoder_ln = nn.LayerNorm(config.d_model)

        self.output_proj = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def encode(self, features: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = self.cnn_stem(features) # [B, C, T//4]
        x = x.transpose(1, 2) # [B, T//4, C]
        x = self.stem_proj(x)
        x = self.encoder_pe(x)
        
        mask = None
        if lengths is not None:
            lengths = lengths // 4
            b, t, _ = x.size()
            mask = torch.arange(t, device=x.device).unsqueeze(0) < lengths.unsqueeze(1)
            mask = mask.unsqueeze(1).unsqueeze(2) # [B, 1, 1, T]
            
        for layer in self.encoder_layers:
            x = layer(x, mask=mask)
        x = self.encoder_ln(x)
        
        return x, mask

    def decode(self, tokens: torch.Tensor, encoder_out: torch.Tensor, encoder_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, t = tokens.size()
        x = self.token_embedding(tokens)
        x = self.decoder_pe(x)

        # Causal mask for autoregressive decoding
        causal_mask = torch.tril(torch.ones((t, t), device=tokens.device)).view(1, 1, t, t)
        
        for layer in self.decoder_layers:
            x = layer(x, encoder_out, self_attn_mask=causal_mask, cross_attn_mask=encoder_mask)
            
        x = self.decoder_ln(x)
        logits = self.output_proj(x)
        return logits

    def forward(self, features: torch.Tensor, tokens: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass for training (teacher forcing).
        """
        encoder_out, encoder_mask = self.encode(features, lengths)
        logits = self.decode(tokens, encoder_out, encoder_mask)
        return logits
