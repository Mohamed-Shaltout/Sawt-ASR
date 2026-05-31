"""Learning rate schedulers."""

import math
from torch.optim.lr_scheduler import LRScheduler

class WarmupCosineScheduler(LRScheduler):
    """Cosine annealing with linear warmup."""
    def __init__(self, optimizer, warmup_steps: int, max_steps: int, min_lr: float = 1e-6, last_epoch: int = -1):
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_steps:
            # Linear warmup
            alpha = self.last_epoch / max(1, self.warmup_steps)
            return [base_lr * alpha for base_lr in self.base_lrs]
        else:
            # Cosine decay
            progress = (self.last_epoch - self.warmup_steps) / max(1, self.max_steps - self.warmup_steps)
            progress = min(1.0, max(0.0, progress))
            return [
                self.min_lr + 0.5 * (base_lr - self.min_lr) * (1.0 + math.cos(math.pi * progress))
                for base_lr in self.base_lrs
            ]
