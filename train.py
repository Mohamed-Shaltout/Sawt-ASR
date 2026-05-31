"""Training entry point for ASR models."""

import argparse
import torch

from config import DataConfig, TrainingConfig, WhisperConfig, XLSRConfig, ConformerConfig
from data.tokenizer import CharTokenizer, BPETokenizer
from data.dataset import get_dataloaders
from models.whisper_model import WhisperModel
from models.xlsr_model import XLSRModel
from models.conformer_model import ConformerModel
from training.trainer import Trainer

def main():
    parser = argparse.ArgumentParser(description="Train Arabic ASR Models")
    parser.add_argument("--model", type=str, required=True, choices=["whisper", "xlsr", "conformer"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    data_config = DataConfig()
    data_config.batch_size = args.batch_size
    train_config = TrainingConfig()
    train_config.model_type = args.model
    train_config.epochs = args.epochs
    train_config.learning_rate = args.lr
    train_config.device = args.device

    print(f"Initializing {args.model.upper()} training pipeline...")

    if args.model == "whisper":
        tokenizer = BPETokenizer(vocab_size=data_config.bpe_vocab_size)
        # Note: In a real scenario, train the BPE tokenizer here if not already trained
        model_config = WhisperConfig()
        model_config.vocab_size = tokenizer.get_vocab_size()
        model = WhisperModel(model_config)
    elif args.model == "xlsr":
        tokenizer = CharTokenizer()
        model_config = XLSRConfig()
        model_config.vocab_size = tokenizer.get_vocab_size()
        model = XLSRModel(model_config)
    else: # conformer
        tokenizer = CharTokenizer()
        model_config = ConformerConfig()
        model_config.vocab_size = tokenizer.get_vocab_size()
        model = ConformerModel(model_config)

    print("Loading datasets...")
    train_loader, val_loader = get_dataloaders(data_config, tokenizer, args.model)

    print("Initializing trainer...")
    pad_id = getattr(tokenizer, 'pad_token_id', 0)
    blank_id = getattr(tokenizer, 'blank_token_id', 0)
    
    trainer = Trainer(
        model=model,
        config=train_config,
        train_loader=train_loader,
        val_loader=val_loader,
        pad_token_id=pad_id,
        blank_token_id=blank_id
    )

    print("Starting training...")
    trainer.fit()

if __name__ == "__main__":
    main()
