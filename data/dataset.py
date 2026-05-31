"""PyTorch dataset implementation for ASR models."""

import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Any
from datasets import load_dataset

from config import DataConfig
from data.audio_utils import load_audio_from_array, spec_augment
from data.features import LogMelFeatureExtractor, RawWaveformExtractor

class ASRDataset(Dataset):
    """
    PyTorch Dataset for Common Voice Arabic.
    Supports both Seq2Seq (Whisper) and CTC (XLS-R, Conformer) targets.
    """
    def __init__(
        self,
        config: DataConfig,
        split: str = "train",
        tokenizer: Any = None,
        model_type: str = "conformer",
        is_train: bool = True
    ):
        self.config = config
        self.model_type = model_type
        self.tokenizer = tokenizer
        self.is_train = is_train
        
        # Load dataset
        self.dataset = load_dataset(
            config.dataset_name,
            config.dataset_language,
            split=split,
            trust_remote_code=True,
            # using streaming for faster startup during development, 
            # though normally you'd download the dataset locally.
        )
        
        # Filter logic can be applied here, omitted for brevity.
        
        # Feature extractors
        if self.model_type in ["whisper", "conformer"]:
            self.feature_extractor = LogMelFeatureExtractor(
                sample_rate=config.sample_rate,
                n_mels=config.n_mels,
                n_fft=config.n_fft,
                hop_length=config.hop_length
            )
        else: # xlsr
            self.feature_extractor = RawWaveformExtractor(sample_rate=config.sample_rate)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.dataset[idx]
        
        audio_array = item["audio"]["array"]
        source_sr = item["audio"]["sampling_rate"]
        
        waveform = load_audio_from_array(audio_array, source_sr, self.config.sample_rate)
        
        features = self.feature_extractor(waveform)
        
        # Data augmentation
        if self.is_train and self.config.spec_augment and self.model_type in ["whisper", "conformer"]:
            features = spec_augment(
                features,
                freq_mask_param=self.config.freq_mask_param,
                time_mask_param=self.config.time_mask_param,
                num_freq_masks=self.config.num_freq_masks,
                num_time_masks=self.config.num_time_masks
            )
            
        text = item["sentence"]
        if self.model_type == "whisper":
            token_ids = self.tokenizer.encode(text, normalize=True, add_special_tokens=True)
        else:
            token_ids = self.tokenizer.encode(text, normalize=True)
            
        return {
            "features": features,
            "input_lengths": features.shape[-1],
            "labels": torch.tensor(token_ids, dtype=torch.long),
            "label_lengths": len(token_ids),
            "text": text
        }

def collate_fn(batch: List[Dict[str, Any]], pad_token_id: int = 0) -> Dict[str, torch.Tensor]:
    """Collate function to pad features and labels dynamically."""
    features = [item["features"] for item in batch]
    labels = [item["labels"] for item in batch]
    input_lengths = torch.tensor([item["input_lengths"] for item in batch], dtype=torch.long)
    label_lengths = torch.tensor([item["label_lengths"] for item in batch], dtype=torch.long)
    texts = [item["text"] for item in batch]
    
    max_feat_len = max(input_lengths).item()
    if features[0].dim() == 2: # mel spec [n_mels, T]
        n_mels = features[0].shape[0]
        padded_features = torch.zeros(len(batch), n_mels, max_feat_len)
        for i, feat in enumerate(features):
            padded_features[i, :, :feat.shape[1]] = feat
    else: # raw waveform [T]
        padded_features = torch.zeros(len(batch), max_feat_len)
        for i, feat in enumerate(features):
            padded_features[i, :feat.shape[0]] = feat
            
    max_label_len = max(label_lengths).item()
    padded_labels = torch.full((len(batch), max_label_len), pad_token_id, dtype=torch.long)
    for i, label in enumerate(labels):
        padded_labels[i, :label.shape[0]] = label
        
    return {
        "features": padded_features,
        "input_lengths": input_lengths,
        "labels": padded_labels,
        "label_lengths": label_lengths,
        "texts": texts
    }

def get_dataloaders(config: DataConfig, tokenizer: Any, model_type: str):
    train_dataset = ASRDataset(config, split="train", tokenizer=tokenizer, model_type=model_type, is_train=True)
    val_dataset = ASRDataset(config, split="validation", tokenizer=tokenizer, model_type=model_type, is_train=False)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.batch_size, 
        shuffle=True, 
        collate_fn=lambda b: collate_fn(b, tokenizer.pad_token_id),
        num_workers=config.num_workers,
        pin_memory=config.pin_memory
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config.batch_size, 
        shuffle=False, 
        collate_fn=lambda b: collate_fn(b, tokenizer.pad_token_id),
        num_workers=config.num_workers,
        pin_memory=config.pin_memory
    )
    
    return train_loader, val_loader
