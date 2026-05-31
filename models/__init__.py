"""Model architectures for Arabic ASR."""

from .whisper_model import WhisperModel
from .xlsr_model import XLSRModel
from .conformer_model import ConformerModel

__all__ = [
    "WhisperModel",
    "XLSRModel",
    "ConformerModel"
]
