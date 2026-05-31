"""End-to-end transcription pipeline."""

import torch
import torch.nn as nn

from data.audio_utils import load_audio
from inference.decoder import GreedyDecoder, get_beam_search_decoder

class Transcriber:
    """High-level transcription pipeline."""
    def __init__(self, model: nn.Module, feature_extractor, tokenizer, 
                 device: str = "cpu", model_type: str = "conformer",
                 use_beam_search: bool = False, beam_width: int = 5):
        self.model = model.to(device)
        self.model.eval()
        self.feature_extractor = feature_extractor
        self.tokenizer = tokenizer
        self.device = device
        self.model_type = model_type
        
        if model_type == "whisper":
            self.bos_token_id = tokenizer.bos_token_id
            self.eos_token_id = tokenizer.eos_token_id
            self.max_target_length = getattr(model.config, 'max_target_length', 448)
        else:
            if use_beam_search:
                self.decoder = get_beam_search_decoder(tokenizer, beam_width)
            else:
                self.decoder = GreedyDecoder(tokenizer)

    def _transcribe_whisper(self, features: torch.Tensor) -> str:
        features = features.to(self.device)
        
        with torch.no_grad():
            encoder_out, encoder_mask = self.model.encode(features)
            
            # Autoregressive generation
            tokens = torch.tensor([[self.bos_token_id]], device=self.device)
            
            for _ in range(self.max_target_length - 1):
                logits = self.model.decode(tokens, encoder_out, encoder_mask)
                next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
                tokens = torch.cat([tokens, next_token], dim=-1)
                
                if next_token.item() == self.eos_token_id:
                    break
                    
        return self.tokenizer.decode(tokens[0].tolist(), skip_special_tokens=True)

    def _transcribe_ctc(self, features: torch.Tensor) -> str:
        features = features.to(self.device)
        input_lengths = torch.tensor([features.size(-1)], device=self.device)
        
        with torch.no_grad():
            logits, out_lengths = self.model(features, input_lengths)
            
        decoded_texts = self.decoder.decode(logits, out_lengths)
        return decoded_texts[0]

    def transcribe(self, audio_path: str) -> str:
        """Transcribe an audio file."""
        waveform = load_audio(audio_path, target_sr=self.feature_extractor.sample_rate)
        features = self.feature_extractor(waveform)
        
        if features.dim() == 2:
            features = features.unsqueeze(0)
            
        if self.model_type == "whisper":
            return self._transcribe_whisper(features)
        else:
            return self._transcribe_ctc(features)
