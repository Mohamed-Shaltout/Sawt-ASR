"""Unified training loop for ASR models."""

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Optional
try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None

from config import TrainingConfig
from training.losses import CTCLossWrapper, LabelSmoothedCrossEntropy
from training.scheduler import WarmupCosineScheduler

class Trainer:
    """Unified trainer for Seq2Seq (CE) and CTC models."""
    def __init__(self, model: nn.Module, config: TrainingConfig, 
                 train_loader: DataLoader, val_loader: DataLoader,
                 pad_token_id: int = 0, blank_token_id: int = 0):
        self.model = model
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = torch.device(config.device)
        
        self.model.to(self.device)
        
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), 
            lr=config.learning_rate, 
            weight_decay=config.weight_decay
        )
        
        total_steps = max(1, len(train_loader) * config.epochs // config.accumulation_steps)
        self.scheduler = WarmupCosineScheduler(
            self.optimizer, 
            warmup_steps=config.warmup_steps,
            max_steps=total_steps,
            min_lr=config.min_lr
        )
        
        if config.model_type == "whisper":
            self.criterion = LabelSmoothedCrossEntropy(smoothing=config.label_smoothing, ignore_index=pad_token_id)
            self.loss_type = "seq2seq"
        else:
            self.criterion = CTCLossWrapper(blank_idx=blank_token_id)
            self.loss_type = "ctc"
            
        self.scaler = torch.cuda.amp.GradScaler(enabled=config.mixed_precision)
        
        self.tb_writer = None
        if config.use_tensorboard and SummaryWriter is not None:
            os.makedirs(config.tensorboard_dir, exist_ok=True)
            self.tb_writer = SummaryWriter(log_dir=config.tensorboard_dir)
            
        os.makedirs(config.checkpoint_dir, exist_ok=True)

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        
        for step, batch in enumerate(self.train_loader):
            features = batch["features"].to(self.device)
            input_lengths = batch["input_lengths"].to(self.device)
            labels = batch["labels"].to(self.device)
            label_lengths = batch["label_lengths"].to(self.device)
            
            with torch.cuda.amp.autocast(enabled=self.config.mixed_precision):
                if self.loss_type == "seq2seq":
                    # Whisper requires input tokens (shifted labels for teacher forcing)
                    decoder_input = labels[:, :-1]
                    target = labels[:, 1:]
                    logits = self.model(features, decoder_input, input_lengths)
                    loss = self.criterion(logits, target)
                else:
                    # CTC models (XLS-R, Conformer)
                    logits, out_lengths = self.model(features, input_lengths)
                    loss = self.criterion(logits, labels, out_lengths, label_lengths)
            
            loss = loss / self.config.accumulation_steps
            self.scaler.scale(loss).backward()
            
            if (step + 1) % self.config.accumulation_steps == 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                self.scheduler.step()
                
            loss_val = loss.item() * self.config.accumulation_steps
            total_loss += loss_val
            
            if (step + 1) % self.config.log_every_n_steps == 0:
                lr = self.scheduler.get_lr()[0]
                print(f"Epoch [{epoch}/{self.config.epochs}] Step [{step}/{len(self.train_loader)}] Loss: {loss_val:.4f} LR: {lr:.2e}")
                if self.tb_writer:
                    global_step = (epoch - 1) * len(self.train_loader) + step
                    self.tb_writer.add_scalar("Train/Loss", loss_val, global_step)
                    self.tb_writer.add_scalar("Train/LR", lr, global_step)
                    
        return total_loss / len(self.train_loader)

    def validate(self, epoch: int) -> float:
        self.model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for batch in self.val_loader:
                features = batch["features"].to(self.device)
                input_lengths = batch["input_lengths"].to(self.device)
                labels = batch["labels"].to(self.device)
                label_lengths = batch["label_lengths"].to(self.device)
                
                if self.loss_type == "seq2seq":
                    decoder_input = labels[:, :-1]
                    target = labels[:, 1:]
                    logits = self.model(features, decoder_input, input_lengths)
                    loss = self.criterion(logits, target)
                else:
                    logits, out_lengths = self.model(features, input_lengths)
                    loss = self.criterion(logits, labels, out_lengths, label_lengths)
                    
                total_loss += loss.item()
                
        val_loss = total_loss / max(1, len(self.val_loader))
        print(f"Epoch [{epoch}/{self.config.epochs}] Validation Loss: {val_loss:.4f}")
        
        if self.tb_writer:
            self.tb_writer.add_scalar("Val/Loss", val_loss, epoch)
            
        return val_loss

    def fit(self):
        """Run full training and validation loop."""
        best_val_loss = float('inf')
        
        for epoch in range(1, self.config.epochs + 1):
            self.train_epoch(epoch)
            val_loss = self.validate(epoch)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                checkpoint_path = os.path.join(self.config.checkpoint_dir, f"best_{self.config.model_type}_model.pt")
                torch.save(self.model.state_dict(), checkpoint_path)
                print(f"Saved new best model to {checkpoint_path}")
                
            if epoch % self.config.save_every_n_epochs == 0:
                checkpoint_path = os.path.join(self.config.checkpoint_dir, f"{self.config.model_type}_epoch_{epoch}.pt")
                torch.save(self.model.state_dict(), checkpoint_path)
                
        if self.tb_writer:
            self.tb_writer.close()
