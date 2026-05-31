"""Metrics computation for ASR evaluation."""

import jiwer
from typing import List, Union

from data.tokenizer import ArabicTextNormalizer

class ASRMetrics:
    """Wrapper around jiwer for WER and CER calculation with Arabic normalization."""
    def __init__(self):
        self.normalizer = ArabicTextNormalizer()

    def _normalize(self, texts: Union[str, List[str]]) -> Union[str, List[str]]:
        if isinstance(texts, str):
            return self.normalizer(texts)
        return [self.normalizer(t) for t in texts]

    def compute_wer(self, references: List[str], predictions: List[str]) -> float:
        """Compute Word Error Rate after normalization."""
        refs = self._normalize(references)
        preds = self._normalize(predictions)
        
        # Handle empty strings to avoid division by zero in jiwer
        refs = [r if r.strip() else "<empty>" for r in refs]
        preds = [p if p.strip() else "<empty>" for p in preds]
        
        return jiwer.wer(refs, preds)

    def compute_cer(self, references: List[str], predictions: List[str]) -> float:
        """Compute Character Error Rate after normalization."""
        refs = self._normalize(references)
        preds = self._normalize(predictions)
        
        refs = [r if r.strip() else "<empty>" for r in refs]
        preds = [p if p.strip() else "<empty>" for p in preds]
        
        return jiwer.cer(refs, preds)

    def get_detailed_metrics(self, reference: str, prediction: str) -> dict:
        """Get detailed breakdown for a single sample."""
        ref = self._normalize(reference)
        pred = self._normalize(prediction)
        
        if not ref.strip():
            ref = "<empty>"
        if not pred.strip():
            pred = "<empty>"
            
        out = jiwer.process_words(ref, pred)
        
        return {
            "wer": out.wer,
            "cer": jiwer.cer(ref, pred),
            "substitutions": out.substitutions,
            "deletions": out.deletions,
            "insertions": out.insertions,
            "hits": out.hits
        }
