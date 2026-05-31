"""
Feature extraction for ASR models.

- LogMelFeatureExtractor: 80-channel log-mel spectrogram (for Whisper & Conformer)
- RawWaveformExtractor: Normalized raw waveform (for XLS-R)
"""

import torch
import torchaudio


class LogMelFeatureExtractor:
    """
    Extracts log-mel spectrogram features from raw audio waveforms.

    Used by the Whisper-style and Conformer models.

    Args:
        sample_rate: Audio sample rate (default 16000).
        n_mels: Number of mel filter banks (default 80).
        n_fft: FFT window size (default 400 = 25ms at 16kHz).
        hop_length: STFT hop size (default 160 = 10ms at 16kHz).
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 80,
        n_fft: int = 400,
        hop_length: int = 160,
    ):
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length

        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            power=2.0,
        )

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Extract log-mel spectrogram from waveform.

        Args:
            waveform: Tensor of shape [1, num_samples] or [num_samples].

        Returns:
            log_mel: Tensor of shape [n_mels, time_steps].
        """
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)

        # Compute mel spectrogram → [1, n_mels, T]
        mel = self.mel_transform(waveform)

        # Log scale with small epsilon for numerical stability
        log_mel = torch.log(mel.clamp(min=1e-10))

        # Normalize to zero mean, unit variance (per-utterance)
        log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-8)

        # Remove batch dim → [n_mels, T]
        return log_mel.squeeze(0)


class RawWaveformExtractor:
    """
    Preprocesses raw waveforms for the XLS-R-style model.

    Simply normalizes the waveform to zero mean and unit variance.
    The TCN feature encoder in the model handles all feature extraction.

    Args:
        sample_rate: Expected sample rate (default 16000).
    """

    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Normalize raw waveform.

        Args:
            waveform: Tensor of shape [1, num_samples] or [num_samples].

        Returns:
            Normalized waveform of shape [num_samples].
        """
        if waveform.dim() == 2:
            waveform = waveform.squeeze(0)

        # Zero-mean, unit-variance normalization
        waveform = (waveform - waveform.mean()) / (waveform.std() + 1e-8)

        return waveform
