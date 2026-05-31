"""Loss functions for ASR training."""

import torch
import torch.nn as nn
import torch.nn.functional as F

class CTCLossWrapper(nn.Module):
    """Wrapper for PyTorch CTCLoss with zero infinity handling."""
    def __init__(self, blank_idx: int = 0):
        super().__init__()
        # zero_infinity=True prevents loss from becoming infinite when
        # input length is too short for the target text length.
        self.ctc_loss = nn.CTCLoss(blank=blank_idx, zero_infinity=True)

    def forward(self, logits: torch.Tensor, labels: torch.Tensor, 
                input_lengths: torch.Tensor, label_lengths: torch.Tensor) -> torch.Tensor:
        # logits are [B, T, V]. CTCLoss expects [T, B, V]
        log_probs = F.log_softmax(logits, dim=-1).transpose(0, 1)
        return self.ctc_loss(log_probs, labels, input_lengths, label_lengths)

class LabelSmoothedCrossEntropy(nn.Module):
    """CrossEntropyLoss with label smoothing (used in Whisper)."""
    def __init__(self, smoothing: float = 0.1, ignore_index: int = 0):
        super().__init__()
        self.smoothing = smoothing
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # logits: [B, T, V] -> [B * T, V]
        # labels: [B, T] -> [B * T]
        logits = logits.view(-1, logits.size(-1))
        labels = labels.view(-1)
        
        loss = F.cross_entropy(logits, labels, label_smoothing=self.smoothing, ignore_index=self.ignore_index)
        return loss
