"""
Audio loading, resampling, and augmentation utilities.

Provides:
- load_audio: Load audio from file and resample to target SR
- spec_augment: SpecAugment (frequency and time masking) on mel spectrograms
- add_noise: Additive Gaussian noise injection
"""

import torch
import torchaudio
import numpy as np


def load_audio(
    file_path: str,
    target_sr: int = 16000,
    mono: bool = True,
) -> torch.Tensor:
    """
    Load an audio file and resample to the target sample rate.

    Args:
        file_path: Path to the audio file.
        target_sr: Target sample rate in Hz.
        mono: If True, convert to mono by averaging channels.

    Returns:
        waveform: Tensor of shape [1, num_samples] (mono) or [C, num_samples].
    """
    import librosa
    
    # librosa.load handles resampling and mono conversion automatically
    waveform_np, _ = librosa.load(file_path, sr=target_sr, mono=mono)
    waveform = torch.from_numpy(waveform_np).float()
    
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)

    return waveform


def load_audio_from_array(
    audio_array: np.ndarray,
    source_sr: int,
    target_sr: int = 16000,
) -> torch.Tensor:
    """
    Convert a numpy audio array to a torch tensor and resample.

    Args:
        audio_array: Numpy array of audio samples.
        source_sr: Source sample rate.
        target_sr: Target sample rate.

    Returns:
        waveform: Tensor of shape [1, num_samples].
    """
    waveform = torch.from_numpy(audio_array).float()
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)

    if source_sr != target_sr:
        resampler = torchaudio.transforms.Resample(
            orig_freq=source_sr, new_freq=target_sr
        )
        waveform = resampler(waveform)

    return waveform


def spec_augment(
    mel_spec: torch.Tensor,
    freq_mask_param: int = 27,
    time_mask_param: int = 100,
    num_freq_masks: int = 2,
    num_time_masks: int = 2,
) -> torch.Tensor:
    """
    Apply SpecAugment to a log-mel spectrogram.

    Applies frequency masking and time masking as described in:
    Park et al., "SpecAugment: A Simple Data Augmentation Method
    for Automatic Speech Recognition", Interspeech 2019.

    Args:
        mel_spec: Tensor of shape [n_mels, time] or [batch, n_mels, time].
        freq_mask_param: Maximum frequency mask width (F).
        time_mask_param: Maximum time mask width (T).
        num_freq_masks: Number of frequency masks to apply.
        num_time_masks: Number of time masks to apply.

    Returns:
        Augmented mel spectrogram with same shape.
    """
    augmented = mel_spec.clone()
    add_batch = False

    if augmented.dim() == 2:
        augmented = augmented.unsqueeze(0)
        add_batch = True

    _, n_mels, time_steps = augmented.shape

    # Frequency masking
    for _ in range(num_freq_masks):
        f = torch.randint(0, min(freq_mask_param, n_mels), (1,)).item()
        f0 = torch.randint(0, max(1, n_mels - f), (1,)).item()
        augmented[:, f0:f0 + f, :] = 0.0

    # Time masking
    for _ in range(num_time_masks):
        t = torch.randint(0, min(time_mask_param, time_steps), (1,)).item()
        t0 = torch.randint(0, max(1, time_steps - t), (1,)).item()
        augmented[:, :, t0:t0 + t] = 0.0

    if add_batch:
        augmented = augmented.squeeze(0)

    return augmented


def add_noise(
    waveform: torch.Tensor,
    snr_db: float = 20.0,
) -> torch.Tensor:
    """
    Add Gaussian noise to a waveform at the specified SNR.

    Args:
        waveform: Tensor of shape [1, num_samples] or [num_samples].
        snr_db: Signal-to-noise ratio in decibels.

    Returns:
        Noisy waveform with same shape.
    """
    signal_power = waveform.pow(2).mean()
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = torch.randn_like(waveform) * noise_power.sqrt()
    return waveform + noise
