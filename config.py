"""
Central configuration module for all ASR model architectures, training,
data processing, and inference hyperparameters.

Each model (Whisper, XLS-R, Conformer) has its own dataclass with scaled-down
defaults suitable for training on a single consumer GPU (8-16GB VRAM).
"""

from dataclasses import dataclass, field
from typing import Optional, List


# ---------------------------------------------------------------------------
# Data Configuration
# ---------------------------------------------------------------------------
@dataclass
class DataConfig:
    """Configuration for the data pipeline."""
    # Dataset
    dataset_name: str = "mozilla-foundation/common_voice_13_0"
    dataset_language: str = "ar"
    max_audio_duration: float = 15.0        # seconds — discard longer clips
    min_audio_duration: float = 0.5         # seconds — discard shorter clips
    sample_rate: int = 16000
    num_workers: int = 2
    pin_memory: bool = True

    # Audio features (for Whisper & Conformer)
    n_mels: int = 80
    n_fft: int = 400                        # 25 ms window at 16 kHz
    hop_length: int = 160                   # 10 ms stride at 16 kHz
    max_mel_length: int = 3000              # max spectrogram frames (~30 s)

    # SpecAugment
    spec_augment: bool = True
    freq_mask_param: int = 27
    time_mask_param: int = 100
    num_freq_masks: int = 2
    num_time_masks: int = 2

    # Tokenizer
    tokenizer_type: str = "char"            # "char" for CTC models, "bpe" for Whisper
    bpe_vocab_size: int = 1500
    bpe_model_path: str = "tokenizer_bpe.json"
    char_vocab_path: str = "tokenizer_char.json"


# ---------------------------------------------------------------------------
# Whisper-Style Model Configuration
# ---------------------------------------------------------------------------
@dataclass
class WhisperConfig:
    """Whisper-style Seq2Seq Transformer (scaled-down)."""
    # Encoder
    n_mels: int = 80
    encoder_layers: int = 6
    encoder_heads: int = 4
    d_model: int = 256
    encoder_ffn_dim: int = 1024
    encoder_dropout: float = 0.1

    # Decoder
    decoder_layers: int = 6
    decoder_heads: int = 4
    decoder_ffn_dim: int = 1024
    decoder_dropout: float = 0.1
    max_target_length: int = 448            # max output token length

    # Vocabulary (set at runtime after tokenizer is built)
    vocab_size: int = 1500

    # CNN Stem
    cnn_channels: int = 256                 # must equal d_model


# ---------------------------------------------------------------------------
# XLS-R-Style Model Configuration
# ---------------------------------------------------------------------------
@dataclass
class XLSRConfig:
    """XLS-R-style Wav2Vec2 encoder + CTC (scaled-down, no self-supervised pre-training)."""
    # TCN Feature Encoder
    tcn_channels: List[int] = field(
        default_factory=lambda: [512, 512, 512, 512, 512, 512, 512]
    )
    tcn_kernel_sizes: List[int] = field(
        default_factory=lambda: [10, 3, 3, 3, 3, 2, 2]
    )
    tcn_strides: List[int] = field(
        default_factory=lambda: [5, 2, 2, 2, 2, 2, 2]
    )

    # Transformer Context Network
    d_model: int = 512
    encoder_layers: int = 12
    encoder_heads: int = 8
    encoder_ffn_dim: int = 2048
    encoder_dropout: float = 0.1

    # Convolutional positional encoding
    conv_pos_kernel: int = 128
    conv_pos_groups: int = 16

    # CTC head
    vocab_size: int = 100                   # Arabic chars + blank + special tokens


# ---------------------------------------------------------------------------
# Conformer Model Configuration
# ---------------------------------------------------------------------------
@dataclass
class ConformerConfig:
    """Conformer encoder + CTC (scaled-down)."""
    # Input
    n_mels: int = 80

    # Conv subsampling
    subsample_channels: int = 256

    # Conformer blocks
    num_blocks: int = 16
    d_model: int = 256
    num_heads: int = 4
    ffn_dim: int = 1024
    conv_kernel_size: int = 31
    dropout: float = 0.1
    ffn_dropout: float = 0.1
    attn_dropout: float = 0.1
    conv_dropout: float = 0.1

    # CTC head
    vocab_size: int = 100                   # Arabic chars + blank + special tokens


# ---------------------------------------------------------------------------
# Training Configuration
# ---------------------------------------------------------------------------
@dataclass
class TrainingConfig:
    """Unified training hyperparameters."""
    # Model selection
    model_type: str = "conformer"           # "whisper", "xlsr", or "conformer"

    # Optimization
    learning_rate: float = 1e-3
    min_lr: float = 1e-6
    weight_decay: float = 1e-2
    warmup_steps: int = 1000
    max_grad_norm: float = 1.0
    label_smoothing: float = 0.1            # only for Whisper (CE loss)

    # Training loop
    epochs: int = 50
    batch_size: int = 16
    accumulation_steps: int = 1
    mixed_precision: bool = True
    seed: int = 42

    # Checkpointing
    checkpoint_dir: str = "checkpoints"
    save_every_n_epochs: int = 5
    log_every_n_steps: int = 50
    use_tensorboard: bool = True
    tensorboard_dir: str = "runs"

    # Device
    device: str = "cuda"                    # "cuda" or "cpu"


# ---------------------------------------------------------------------------
# Inference Configuration
# ---------------------------------------------------------------------------
@dataclass
class InferenceConfig:
    """Inference / decoding settings."""
    beam_width: int = 5
    use_beam_search: bool = False           # False → greedy
    max_decode_length: int = 448
    temperature: float = 1.0
