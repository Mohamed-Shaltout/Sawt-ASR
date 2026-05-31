"""Attention mechanisms for ASR models."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional

class MultiHeadSelfAttention(nn.Module):
    """Standard Multi-Head Self-Attention."""
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, seq_len, _ = x.size()

        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        if mask is not None:
            # Mask should be broadcastable to [B, num_heads, seq_len, seq_len]
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        context = torch.matmul(attn, v)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        
        return self.out_proj(context)

class MultiHeadCrossAttention(nn.Module):
    """Multi-Head Cross-Attention for Encoder-Decoder architectures."""
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, q_len, _ = q.size()
        k_len = k.size(1)

        q_state = self.q_proj(q).view(batch_size, q_len, self.num_heads, self.d_k).transpose(1, 2)
        k_state = self.k_proj(k).view(batch_size, k_len, self.num_heads, self.d_k).transpose(1, 2)
        v_state = self.v_proj(v).view(batch_size, k_len, self.num_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(q_state, k_state.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        context = torch.matmul(attn, v_state)
        context = context.transpose(1, 2).contiguous().view(batch_size, q_len, self.d_model)
        
        return self.out_proj(context)

class RelativeMultiHeadAttention(nn.Module):
    """Multi-Head Attention with Relative Positional Encoding (Conformer style)."""
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.pos_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)

        self.u = nn.Parameter(torch.Tensor(self.num_heads, self.d_k))
        self.v = nn.Parameter(torch.Tensor(self.num_heads, self.d_k))
        
        nn.init.xavier_uniform_(self.u.unsqueeze(0).unsqueeze(0))
        nn.init.xavier_uniform_(self.v.unsqueeze(0).unsqueeze(0))
        
        self.dropout = nn.Dropout(dropout)

    def _rel_shift(self, x: torch.Tensor) -> torch.Tensor:
        """Shift the relative attention score matrix."""
        b, h, l, t = x.size()
        zero_pad = torch.zeros((b, h, l, 1), device=x.device, dtype=x.dtype)
        x_padded = torch.cat([zero_pad, x], dim=-1)
        x_padded = x_padded.view(b, h, t + 1, l)
        x_padded = x_padded[:, :, 1:]
        x_shifted = x_padded.view(b, h, l, t)
        return x_shifted[:, :, :, :l]

    def forward(self, x: torch.Tensor, pos_emb: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, seq_len, _ = x.size()

        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        
        # pos_emb is [2*seq_len-1, d_model]
        p = self.pos_proj(pos_emb).view(-1, self.num_heads, self.d_k).transpose(0, 1)

        q_with_u = q + self.u.unsqueeze(0).unsqueeze(2)
        q_with_v = q + self.v.unsqueeze(0).unsqueeze(2)

        matrix_ac = torch.matmul(q_with_u, k.transpose(-2, -1))
        matrix_bd = torch.matmul(q_with_v, p.transpose(-2, -1))
        matrix_bd = self._rel_shift(matrix_bd)

        scores = (matrix_ac + matrix_bd) / math.sqrt(self.d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        context = torch.matmul(attn, v)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        
        return self.out_proj(context)
