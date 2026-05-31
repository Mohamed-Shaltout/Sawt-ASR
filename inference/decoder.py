"""Decoding algorithms for CTC models."""

import torch
from typing import List

class GreedyDecoder:
    """Greedy decoding for CTC models."""
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.blank_id = tokenizer.blank_token_id

    def decode(self, logits: torch.Tensor, lengths: torch.Tensor = None) -> List[str]:
        # logits: [B, T, V]
        probs = torch.softmax(logits, dim=-1)
        preds = torch.argmax(probs, dim=-1)
        
        batch_size = preds.size(0)
        decoded_texts = []
        
        for i in range(batch_size):
            pred = preds[i]
            if lengths is not None:
                pred = pred[:lengths[i]]
                
            # Remove consecutive duplicates
            pred_dedup = []
            prev_token = None
            for token in pred.tolist():
                if token != prev_token:
                    pred_dedup.append(token)
                prev_token = token
                
            # Remove blanks
            pred_filtered = [t for t in pred_dedup if t != self.blank_id]
            
            text = self.tokenizer.decode(pred_filtered)
            decoded_texts.append(text)
            
        return decoded_texts

def get_beam_search_decoder(tokenizer, beam_width: int = 5):
    """Beam search decoder using pyctcdecode."""
    try:
        from pyctcdecode import build_ctcdecoder
    except ImportError:
        print("pyctcdecode not installed. Falling back to greedy decoder.")
        return GreedyDecoder(tokenizer)
        
    vocab = [tokenizer.idx2char[i] for i in range(tokenizer.get_vocab_size())]
    # pyctcdecode typically expects the blank token to be mapped to an empty string in the vocab list
    vocab[tokenizer.blank_token_id] = ""
    
    decoder = build_ctcdecoder(vocab)
    
    class BeamSearchWrapper:
        def __init__(self, decoder, beam_width):
            self.decoder = decoder
            self.beam_width = beam_width
            
        def decode(self, logits: torch.Tensor, lengths: torch.Tensor = None) -> List[str]:
            batch_size = logits.size(0)
            decoded_texts = []
            
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            
            for i in range(batch_size):
                prob = probs[i]
                if lengths is not None:
                    prob = prob[:lengths[i].item()]
                    
                text = self.decoder.decode(prob, beam_width=self.beam_width)
                decoded_texts.append(text)
                
            return decoded_texts
            
    return BeamSearchWrapper(decoder, beam_width)
